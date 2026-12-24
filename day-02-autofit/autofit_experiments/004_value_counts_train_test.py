import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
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
    """Exact-value target encodings for single columns and selected pairs,
    plus a logistic-regression risk score on their log-odds.

    Training rows: every rate is out of fold (inner splits), and the risk score
    is nested out of fold (the LR that scores a row never saw that row's label,
    neither directly nor through other rows' rates). New rows: rates from all
    training rows, LR fit on the training rows' out-of-fold rates.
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
        F = np.column_stack([_logit(oof[n]) for n in names])

        # 4) nested OOF risk score for training rows
        risk = np.empty(len(X))
        for f in range(self.n_inner):
            hold = folds == f
            rest = ~hold
            Fr = np.column_stack([_logit(self._oof(fcodes[n], yv, folds, self._size(n), subset=rest)[rest]) for n in names])
            Fh = np.column_stack([
                _logit(self._enc(fcodes[n][hold], self._stats(fcodes[n][rest], yv[rest], self._size(n))))
                for n in names
            ])
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Fr, yv[rest])
            risk[hold] = lr.decision_function(Fh)

        # 5) state for new rows: rates from all training rows, LR on OOF rates
        self.names_ = names
        self.full_stats_ = {n: self._stats(fcodes[n], yv, self._size(n)) for n in names}
        self.lr_ = LogisticRegression(C=1.0, max_iter=2000).fit(F, yv)

        out = {self._fname(n): oof[n] for n in names}
        out["te_risk_score"] = risk
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)

    def transform(self, X):
        codes = self._codes_new(X)
        fcodes = self._feature_codes(codes)
        rates = {n: self._enc(fcodes[n], self.full_stats_[n]) for n in self.names_}
        F = np.column_stack([_logit(rates[n]) for n in self.names_])
        out = {self._fname(n): rates[n] for n in self.names_}
        out["te_risk_score"] = self.lr_.decision_function(F)
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)


class ValueCounts(BaseEstimator, TransformerMixin):
    """Count of each exact value per raw column over the training rows plus the
    rows to predict (no target), learned in fit and looked up in transform."""

    def fit(self, X, y=None):
        self.cols_ = [c for c in X.columns if not c.endswith("__te") and c != "te_risk_score"]
        rows = unlabeled_rows()
        both = X[self.cols_] if rows is None else pd.concat([X[self.cols_], rows[self.cols_]])
        self.counts_ = {c: _key(both[c]).value_counts() for c in self.cols_}
        return self

    def transform(self, X):
        out = {f"{c}__cnt": _key(X[c]).map(self.counts_[c]).astype(float).fillna(0.0).values for c in self.cols_}
        return pd.concat([X, pd.DataFrame(out, index=X.index)], axis=1)


pipeline = Pipeline([
    ("te", TERiskFeatures()),
    ("cnt", ValueCounts()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="value_counts_train_test",
    description="003 + per-column exact-value counts over the fold training rows plus the rows to predict (unlabeled_rows), learned in fit",
    based_on="003_train_oof_value_te",
    single_fold=True,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
