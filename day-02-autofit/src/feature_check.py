"""Which columns carry nothing? Drop-one test with a free model on the shared fold 0."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
df = pd.read_csv(D / "train_folds.csv")
y = (df.attrition == "Yes").to_numpy(int)
X = df.drop(columns=["id", "attrition", "fold"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool:
        X[c] = X[c].astype(str).astype("category")
va = df.fold.to_numpy() == 0
tr_idx = np.flatnonzero(~va); rng = np.random.default_rng(0); tr_idx = rng.choice(tr_idx, 250_000, replace=False)
P = dict(categorical_features="from_dtype", max_iter=400, learning_rate=0.06, max_leaf_nodes=15,
         min_samples_leaf=200, l2_regularization=1.0, random_state=0)
def fit(cols, seeds=(0, 1)):
    return np.mean([roc_auc_score(y[va], H(**{**P, "random_state": s}).fit(X.iloc[tr_idx][cols], y[tr_idx])
                    .predict_proba(X[va][cols])[:, 1]) for s in seeds])
allc = list(X.columns); base = fit(allc); print(f"all {len(allc)} columns: AUC {base:.5f}")
cands = ["gender", "education_level", "marital_status", "department", "job_role", "uses_ai_tools_at_work",
         "business_travel_days_per_year", "stock_option_level", "training_hours", "age", "num_prior_companies",
         "total_working_years", "years_at_company", "monthly_income"]
for c in cands:
    print(f"  drop {c:30s} {fit([k for k in allc if k != c]) - base:+.5f}", flush=True)
