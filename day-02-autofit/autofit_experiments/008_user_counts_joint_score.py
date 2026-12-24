import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model, load_table, unlabeled_rows

# Load extra tables
original = load_table("/path/to/.autofit/sessions/711d6e/work/data/original.csv")
extra_tables = {"original": original}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {}


def _key(s):
    """Type-stable key for exact value matching (strings/bools as str, numerics rounded)."""
    if s.dtype == bool or s.dtype == object:
        return s.astype(object).where(~pd.isna(s), "__nan__").astype(str)
    return pd.to_numeric(s, errors="coerce").round(4)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class TERiskFeatures(BaseEstimator, TransformerMixin):
    """Exact-value target encodings for single columns and selected pairs (as in 004),
    without 004's LR risk score (replaced by JointRiskScore).

    Training rows: every rate is out of fold (inner splits). New rows: rates from
    all training rows.
    """

    def __init__(self, smoothing=20.0, n_inner=5, n_top_cols=12, n_pairs=8, seed=0):
        self.smoothing = smoothing
        self.n_inner = n_inner
        self.n_top_cols = n_top_cols
        self.n_pairs = n_pairs
        self.seed = seed

    # ---------- helpers ----------
    @staticmethod
    def _y(y):
        y = pd.Series(np.asarray(y))
        if y.dtype == object or y.dtype == bool:
            return y.astype(str).isin(["Yes", "True", "1"]).astype(float).values
        return y.astype(float).values

    def _codes_fit(self, X):
        self.uniques_, codes = {}, {}
        for c in self.cols_:
            code, uniq = pd.factorize(_key(X[c]))
            self.uniques_[c] = pd.Index(uniq)
            codes[c] = code.astype(np.int64)
        return codes

    def _codes_new(self, X):
        return {c: self.uniques_[c].get_indexer(_key(X[c])).astype(np.int64) for c in self.cols_}

    def _pair_code(self, codes, a, b):
        nb = len(self.uniques_[b]) + 1
        ca, cb = codes[a], codes[b]
        out = ca * nb + cb
        out[(ca < 0) | (cb < 0)] = -1
        return out

    def _size(self, name):
        if isinstance(name, tuple):
            return (len(self.uniques_[name[0]]) + 1) * (len(self.uniques_[name[1]]) + 1)
        return len(self.uniques_[name])

    def _stats(self, code, yv, size):
        ok = code >= 0
        s = np.bincount(code[ok], weights=yv[ok], minlength=size)
        n = np.bincount(code[ok], minlength=size).astype(float)
        return s, n, yv.mean()

    def _enc(self, code, stats):
        s, n, p = stats
        out = np.full(len(code), p, dtype=float)
        ok = code >= 0
        out[ok] = (s[code[ok]] + self.smoothing * p) / (n[code[ok]] + self.smoothing)
        return out

    def _oof(self, code, yv, folds, size, subset=None):
        """OOF encoding over rows in `subset` (bool mask), splits from `folds`."""
        if subset is None:
            subset = np.ones(len(code), bool)
        enc = np.full(len(code), np.nan)
        for f in np.unique(folds[subset]):
            tr = subset & (folds != f)
            va = subset & (folds == f)
            enc[va] = self._enc(code[va], self._stats(code[tr], yv[tr], size))
        return enc

    def _feature_codes(self, codes):
        fc = {c: codes[c] for c in self.cols_}
        for a, b in self.pairs_:
            fc[(a, b)] = self._pair_code(codes, a, b)
        return fc

    @staticmethod
    def _fname(name):
        return f"{name[0]}__x__{name[1]}__te" if isinstance(name, tuple) else f"{name}__te"

    # ---------- sklearn API ----------
    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        yv = self._y(y)
        self.cols_ = list(X.columns)
        codes = self._codes_fit(X)
        rng = np.random.RandomState(self.seed)
        folds = rng.randint(0, self.n_inner, len(X))

        # 1) single-column OOF rates and their AUC on the training rows
        single = {c: self._oof(codes[c], yv, folds, self._size(c)) for c in self.cols_}
        auc = {c: abs(roc_auc_score(yv, single[c]) - 0.5) + 0.5 for c in self.cols_}

        # 2) choose pairs among the top single columns by OOF AUC gain over the better single
        top = sorted(self.cols_, key=lambda c: -auc[c])[: self.n_top_cols]
        gains = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                self.pairs_ = []
                pc = self._pair_code(codes, a, b)
                e = self._oof(pc, yv, folds, self._size((a, b)))
                g = roc_auc_score(yv, e) - max(auc[a], auc[b])
                gains.append((g, a, b))
        gains.sort(reverse=True)
        self.pairs_ = [(a, b) for g, a, b in gains[: self.n_pairs] if g > 0]

        fcodes = self._feature_codes(codes)
        names = list(fcodes)

        # 3) OOF rates for all features (training-row features)
        oof = {n: (single[n] if n in single else self._oof(fcodes[n], yv, folds, self._size(n))) for n in names}
        # 4) state for new rows: rates from all training rows
        self.names_ = names
        self.full_stats_ = {n: self._stats(fcodes[n], yv, self._size(n)) for n in names}

        out = {self._fname(n): oof[n] for n in names}
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)

    def transform(self, X):
        codes = self._codes_new(X)
        fcodes = self._feature_codes(codes)
        rates = {n: self._enc(fcodes[n], self.full_stats_[n]) for n in self.names_}
        out = {self._fname(n): rates[n] for n in self.names_}
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)


class JointRiskScore(BaseEstimator, TransformerMixin):
    """One L2-regularized logistic regression fit jointly on
    (a) a one-hot level for every exact value of every column (penalty lam_exact), and
    (b) for numeric columns with > min_unique_bins distinct values, one-hot quantile bins
        at widths 8 and 40 (edges from the fit's training rows; penalty lam_bin).
    Penalty lambda/2*b^2 added to the summed log loss; intercept unpenalized.
    Sparse implementation: one int32 code array per block, linear predictor by
    coefficient lookup, gradient by np.bincount; L-BFGS-B on coefficients rescaled by
    1/sqrt(0.11*level_count + lambda).
    Only the raw columns (not the __te rates) enter the fit.
    The single output column `joint_risk_score` is the linear predictor (log-odds).
    Training rows get out-of-fold scores (n_inner random splits); new rows get the
    fit on all training rows. Unseen exact values / missing bins contribute 0.
    """

    def __init__(self, lam_exact=120.0, lam_bin=5.0, bins=(8, 40), min_unique_bins=15,
                 n_inner=5, maxiter=80, maxcor=20, seed=0):
        self.lam_exact = lam_exact
        self.lam_bin = lam_bin
        self.bins = bins
        self.min_unique_bins = min_unique_bins
        self.n_inner = n_inner
        self.maxiter = maxiter
        self.maxcor = maxcor
        self.seed = seed

    @staticmethod
    def _y(y):
        y = pd.Series(np.asarray(y))
        if y.dtype == object or y.dtype == bool:
            return y.astype(str).isin(["Yes", "True", "1"]).astype(np.float64).values
        return y.astype(np.float64).values

    # ----- codes -----
    def _exact_codes(self, X):
        return [self.uniques_[c].get_indexer(_key(X[c])).astype(np.int32) for c in self.cols_]

    @staticmethod
    def _bin_edges(v, nb):
        v = v[~np.isnan(v)]
        q = np.quantile(v, np.linspace(0, 1, nb + 1)[1:-1])
        return np.unique(q)

    @staticmethod
    def _bin_code(v, edges):
        code = np.searchsorted(edges, v, side="right").astype(np.int32)
        code[np.isnan(v)] = -1
        return code

    def _block_spec(self, exact_codes, num_vals, rows):
        """Blocks for a fit on `rows`: list of (codes_all_rows, n_levels, lam), plus bin edges."""
        blocks = []
        for c, code in zip(self.cols_, exact_codes):
            blocks.append((code, len(self.uniques_[c]), self.lam_exact))
        edges_all = []
        for c in self.bin_cols_:
            v = num_vals[c]
            for nb in self.bins:
                e = self._bin_edges(v[rows], nb)
                edges_all.append((c, e))
                blocks.append((self._bin_code(v, e), len(e) + 1, self.lam_bin))
        return blocks, edges_all

    # ----- solver -----
    def _fit_lr(self, blocks, rows, yv):
        y = yv[rows]
        codes = [b[0][rows] for b in blocks]
        sizes = [b[1] for b in blocks]
        offs = np.concatenate([[0], np.cumsum(sizes)])
        K = int(offs[-1])
        lam = np.concatenate([np.full(s, l, dtype=np.float64) for s, l in zip(sizes, [b[2] for b in blocks])])
        cnt = np.concatenate([
            np.bincount(cd[cd >= 0], minlength=s).astype(np.float64) for cd, s in zip(codes, sizes)
        ])
        scale = 1.0 / np.sqrt(0.11 * cnt + lam)
        oks = [cd >= 0 for cd in codes]
        allok = [ok.all() for ok in oks]
        pbar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        b0_init = np.log(pbar / (1 - pbar))

        def f(theta):
            b0 = theta[0]
            b = theta[1:] * scale
            eta = np.full(len(y), b0)
            for j, cd in enumerate(codes):
                bb = b[offs[j]:offs[j + 1]]
                if allok[j]:
                    eta += bb[cd]
                else:
                    eta[oks[j]] += bb[cd[oks[j]]]
            # log loss sum: log(1+exp(eta)) - y*eta
            loss = np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(lam * b * b)
            r = 1.0 / (1.0 + np.exp(-eta)) - y
            g = np.empty(K + 1)
            g[0] = r.sum()
            for j, cd in enumerate(codes):
                if allok[j]:
                    gb = np.bincount(cd, weights=r, minlength=sizes[j])
                else:
                    gb = np.bincount(cd[oks[j]], weights=r[oks[j]], minlength=sizes[j])
                g[1 + offs[j]:1 + offs[j + 1]] = gb
            g[1:] = (g[1:] + lam * b) * scale
            return loss, g

        theta0 = np.zeros(K + 1)
        theta0[0] = b0_init
        res = minimize(f, theta0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter, "maxcor": self.maxcor})
        th = res.x
        return th[0], [th[1:][offs[j]:offs[j + 1]] * scale[offs[j]:offs[j + 1]] for j in range(len(blocks))]

    @staticmethod
    def _predict(b0, coefs, codes, idx=None):
        n = len(codes[0]) if idx is None else int(idx.sum())
        eta = np.full(n, b0)
        for bb, cd in zip(coefs, codes):
            if idx is not None:
                cd = cd[idx]
            ok = (cd >= 0) & (cd < len(bb))
            eta[ok] += bb[cd[ok]]
        return eta

    # ----- sklearn API -----
    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        yv = self._y(y)
        n = len(X)
        self.cols_ = [c for c in X.columns if not c.endswith("__te")]
        self.uniques_ = {}
        exact = []
        for c in self.cols_:
            code, uniq = pd.factorize(_key(X[c]))
            self.uniques_[c] = pd.Index(uniq)
            exact.append(code.astype(np.int32))
        num_vals = {}
        self.bin_cols_ = []
        for c in self.cols_:
            s = X[c]
            if s.dtype != bool and s.dtype != object and pd.api.types.is_numeric_dtype(s):
                if s.nunique() > self.min_unique_bins:
                    self.bin_cols_.append(c)
                    num_vals[c] = pd.to_numeric(s, errors="coerce").astype(np.float64).values

        folds = np.random.RandomState(self.seed).randint(0, self.n_inner, n)
        risk = np.empty(n)
        for f in range(self.n_inner):
            hold = folds == f
            rest = ~hold
            blocks, _ = self._block_spec(exact, num_vals, rest)
            b0, coefs = self._fit_lr(blocks, rest, yv)
            risk[hold] = self._predict(b0, coefs, [b[0] for b in blocks], hold)

        allrows = np.ones(n, bool)
        blocks, self.edges_ = self._block_spec(exact, num_vals, allrows)
        self.b0_, self.coefs_ = self._fit_lr(blocks, allrows, yv)
        return pd.concat([X, pd.DataFrame({"joint_risk_score": risk}, index=X.index)], axis=1)

    def transform(self, X):
        codes = self._exact_codes(X)
        for c, e in self.edges_:
            v = pd.to_numeric(X[c], errors="coerce").astype(np.float64).values
            codes.append(self._bin_code(v, e))
        eta = self._predict(self.b0_, self.coefs_, codes)
        return pd.concat([X, pd.DataFrame({"joint_risk_score": eta}, index=X.index)], axis=1)


class ValueCounts(BaseEstimator, TransformerMixin):
    """Count of each exact value per raw column over the training rows plus the
    rows to predict (no target), learned in fit and looked up in transform."""

    def fit(self, X, y=None):
        self.cols_ = [c for c in X.columns if not c.endswith("__te") and c != "joint_risk_score"]
        rows = unlabeled_rows()
        both = X[self.cols_] if rows is None else pd.concat([X[self.cols_], rows[self.cols_]])
        self.counts_ = {c: _key(both[c]).value_counts() for c in self.cols_}
        return self

    def transform(self, X):
        out = {f"{c}__cnt": _key(X[c]).map(self.counts_[c]).astype(float).fillna(0.0).values for c in self.cols_}
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)


pipeline = Pipeline([
    ("te", TERiskFeatures()),
    ("risk", JointRiskScore()),
    ("cnt", ValueCounts()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="user_counts_joint_score",
    description=(
        "User-requested: 004 (27 raw + 003's OOF exact-value rates + up to 8 pair rates + per-column value counts "
        "over training rows plus rows to predict) with the old te_risk_score replaced by 007's joint_risk_score "
        "(joint L2 logistic regression on exact-value one-hots, lambda 120, and 8/40 quantile-bin one-hots, "
        "lambda 5, fit on the 27 raw columns only; OOF over 5 inner splits for training rows). Else as 004"
    ),
    based_on="004_value_counts_train_test",
    single_fold=True,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
