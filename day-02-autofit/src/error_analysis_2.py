"""Is anything left in the residuals? Pairs of columns, and closeness to the original 5,000 rows."""
import numpy as np, pandas as pd, itertools
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data"
tr = pd.read_csv(D / "train.csv"); og = pd.read_csv(D / "original/employee_attrition_hr_2026.csv")
y = (tr.attrition == "Yes").to_numpy(int)
p = 1 / (1 + np.exp(-np.load(D / "bank/stack/stack_oof_logit.npy").astype(float)))
r, w = y - p, p * (1 - p)

def ztable(keys, min_n=300):
    g = pd.DataFrame({"r": r, "w": w}).groupby(keys).agg(n=("r", "size"), r=("r", "sum"), w=("w", "sum"))
    g = g[g.n >= min_n]; g["z"] = g.r / np.sqrt(g.w); return g

top = ["burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
       "overtime_hours_per_week", "salary_hike_pct", "performance_rating", "years_since_promotion",
       "perceived_ai_job_risk", "work_mode", "job_level", "commute_minutes"]
print("Pairs of columns: cells (exact value pairs, n>=300) with |z|>3; chance expects 0.27%")
rows = []
for a, b in itertools.combinations(top, 2):
    t = ztable([tr[a].to_numpy(), tr[b].to_numpy()])
    if len(t): rows.append((a, b, len(t), int((t.z.abs() > 3).sum()), round(100 * (t.z.abs() > 3).mean(), 2),
                            round(float(t.z.abs().max()), 2)))
pr = pd.DataFrame(rows, columns=["a", "b", "cells", "|z|>3", "%", "max|z|"]).sort_values("%", ascending=False)
print(pr.head(12).to_string(index=False)); print("all pairs: %.2f%% of %d cells" % (100 * pr["|z|>3"].sum() / pr.cells.sum(), pr.cells.sum()))

# closeness to the original rows: label of the nearest original employee
num = [c for c in og.columns if c not in ("employee_id", "attrition") and pd.api.types.is_numeric_dtype(og[c])]
mu, sd = og[num].mean(), og[num].std()
nn = NearestNeighbors(n_neighbors=5).fit(((og[num] - mu) / sd).to_numpy())
dist, idx = nn.kneighbors(((tr[num] - mu) / sd).to_numpy())
oy = (og.attrition == "Yes").to_numpy(int)
k1, k5 = oy[idx[:, 0]], oy[idx].mean(1)
t = ztable([k1]); print("\nNearest original employee left? residual z:", t.z.round(2).to_dict(), "rows:", t.n.to_dict())
close = dist[:, 0] < np.quantile(dist[:, 0], 0.05)
t = ztable([close.astype(int), k1]); print("Closest 5% only, by nearest label:", t[["n", "z"]].round(2).to_dict("index"))
t = ztable([np.round(k5, 1)]); print("Share of 5 nearest originals who left -> residual z:", t.z.round(2).to_dict())
