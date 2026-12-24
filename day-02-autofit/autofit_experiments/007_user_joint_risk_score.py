from autofit.core import evaluate, get_model, load_table
from sklearn.pipeline import Pipeline

# Load extra tables
original = load_table("/path/to/.autofit/sessions/711d6e/work/data/original.csv")
extra_tables = {"original": original}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {}

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin


def _key(s):
    """Type-stable key for exact value matching (strings/bools as str, numerics rounded)."""
    if s.dtype == bool or s.dtype == object:
        return s.astype(object).where(~pd.isna(s), "__nan__").astype(str)
    return pd.to_numeric(s, errors="coerce").round(4)


class JointRiskScore(BaseEstimator, TransformerMixin):
    """One L2-regularized logistic regression fit jointly on
    (a) a one-hot level for every exact value of every column (penalty lam_exact), and
    (b) for numeric columns with > min_unique_bins distinct values, one-hot quantile bins
        at widths 8 and 40 (edges from the fit's training rows; penalty lam_bin).
    Penalty lambda/2*b^2 added to the summed log loss; intercept unpenalized.
    Sparse implementation: one int32 code array per block, linear predictor by
    coefficient lookup, gradient by np.bincount; L-BFGS-B on coefficients rescaled by
    1/sqrt(0.11*level_count + lambda).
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
        self.cols_ = list(X.columns)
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


pipeline = Pipeline([
    ("risk", JointRiskScore()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="user_joint_risk_score",
    description=(
        "User-requested: 005's 27 raw columns + ONE risk score, with the score replaced by a joint "
        "L2 logistic regression on one-hot exact-value levels of all 27 columns (lambda 120) plus 8- and "
        "40-bin quantile one-hots for the 16 numeric columns with >15 distinct values (lambda 5), penalty "
        "lambda/2*b^2 on the summed log loss, intercept unpenalized, no pairs. Feature = log-odds; out of fold "
        "for training rows (5 inner splits), full fit for new rows. Sparse bincount gradient, L-BFGS-B "
        "(maxiter 80, maxcor 20) with 1/sqrt(0.11*count+lambda) rescaling. Standalone fold-0 AUC 0.8356"
    ),
    based_on="005_user_risk_score_only",
    single_fold=True,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
