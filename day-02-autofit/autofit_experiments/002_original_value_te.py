import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/path/to/.autofit/sessions/711d6e/work/data/original.csv")
extra_tables = {"original": original}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {}


def _key(s):
    """Hashable, type-stable key for exact value matching."""
    if s.dtype == bool or s.dtype == object:
        return s.astype(str).where(~s.isna(), "__nan__")
    return pd.to_numeric(s, errors="coerce").round(4)


class OriginalValueTE(ExtraTablesTransformer):
    """Per-column exact-value attrition rate and count learned from `original`."""

    smoothing = 10.0

    def build_features(self, X, extra_tables):
        if not hasattr(self, "maps_"):
            orig = extra_tables["original"]
            y = (orig["attrition"].astype(str) == "Yes").astype(float)
            prior = y.mean()
            self.prior_ = prior
            self.maps_ = {}
            for c in orig.columns:
                if c in ("employee_id", "attrition"):
                    continue
                k = _key(orig[c])
                g = y.groupby(k).agg(["sum", "count"])
                te = (g["sum"] + self.smoothing * prior) / (g["count"] + self.smoothing)
                self.maps_[c] = (te.to_dict(), g["count"].to_dict())
        X = X.copy()
        new = {}
        for c, (te, cnt) in self.maps_.items():
            if c not in X.columns:
                continue
            k = _key(X[c])
            new[f"{c}__orig_te"] = k.map(te).astype(float).fillna(self.prior_).values
            new[f"{c}__orig_cnt"] = k.map(cnt).astype(float).fillna(0.0).values
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


pipeline = Pipeline([
    ("features", OriginalValueTE(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="original_value_te",
    description="Add per-column exact-value attrition rate (smoothed, m=10) and value count learned from the original 5k table",
    based_on="baseline",
    single_fold=True,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
