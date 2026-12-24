"""Error analysis of the community stack (393 public models), out of fold. No API calls."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data"
tr = pd.read_csv(D / "train.csv")
y = (tr.attrition == "Yes").to_numpy(int)
folds = np.load(D / "bank/folds_skf5_seed42.npy")
z = np.load(D / "bank/stack/stack_oof_logit.npy").astype(float)
p = 1 / (1 + np.exp(-z))
feat = [c for c in tr.columns if c not in ("id", "attrition")]

print(f"stack OOF AUC {roc_auc_score(y, p):.6f}  logloss {log_loss(y, p):.5f}  base rate {y.mean():.4f}")

# 1. calibration by decile
q = pd.qcut(p, 10, labels=False)
cal = pd.DataFrame({"q": q, "y": y, "p": p}).groupby("q").agg(n=("y", "size"), actual=("y", "mean"), predicted=("p", "mean"))
print("\n1. Calibration by predicted-risk decile\n", cal.round(4).to_string())

# 2. How separable is the data at all? distribution of p
print("\n2. Share of rows by predicted risk:",
      {k: round(float(v), 3) for k, v in zip(["<5%", "5-20%", "20-50%", ">50%"],
       np.histogram(p, [0, .05, .2, .5, 1])[0] / len(p))})
print("   positives with p<10%:", int(((p < .1) & (y == 1)).sum()), "of", int(y.sum()),
      "| negatives with p>50%:", int(((p > .5) & (y == 0)).sum()))

# 3. Residual bias per exact value: z = sum(y-p)/sqrt(sum p(1-p)); |z|>3 is unusual
rows = []
for c in feat:
    g = pd.DataFrame({"v": tr[c], "r": y - p, "w": p * (1 - p), "y": y, "p": p}).groupby("v")
    s = g.agg(n=("r", "size"), r=("r", "sum"), w=("w", "sum"))
    s["z"] = s.r / np.sqrt(s.w)
    big = s[(s.n >= 200)]
    rows.append((c, len(s), int((big.z.abs() > 3).sum()), round(float(big.z.abs().max()), 2),
                 big.z.abs().idxmax()))
res = pd.DataFrame(rows, columns=["column", "values", "values_|z|>3", "max_|z|", "worst_value"])
print("\n3. Is any exact value systematically mis-predicted? (expected ~0.3% of values with |z|>3 by chance)")
print(res.sort_values("max_|z|", ascending=False).to_string(index=False))

# 4. Ranking quality inside slices
print("\n4. AUC inside slices (how well it ranks people who look alike on that column)")
for c in ["work_mode", "job_level", "performance_rating", "department", "uses_ai_tools_at_work"]:
    d = {str(v): round(roc_auc_score(y[m], p[m]), 4) for v in tr[c].unique() for m in [tr[c].to_numpy() == v]}
    print(f"   {c}: {d}")
for c in ["burnout_score", "engagement_score"]:
    b = pd.cut(tr[c], [0, 3, 5, 7, 10.1])
    print(f"   {c} bins:", {str(k): (round(roc_auc_score(y[b == k], p[b == k]), 4), int((b == k).sum()))
                              for k in b.cat.categories})

# 5. Where do the 393 models disagree, and does it matter?
info = pd.read_csv(D / "bank/members.csv"); names = info[(info.group == "shared") & info.in_stack.astype(bool)].name
O = np.column_stack([np.load(D / f"bank/oof/{n}.npy") for n in names]).astype(np.float32)
sd = O.std(1); mean_corr = np.corrcoef(O[::50].T)[np.triu_indices(O.shape[1], 1)].mean()
print(f"\n5. {O.shape[1]} members, mean pairwise correlation of logits {mean_corr:.4f}")
qd = pd.qcut(sd, 5, labels=["agree most", "2", "3", "4", "disagree most"])
print("   AUC by member disagreement:", {k: round(roc_auc_score(y[qd == k], p[qd == k]), 4) for k in qd.categories})

# 6. Confident misses: who leaves although every model says they stay?
miss = (y == 1) & (p < 0.05)
cols = ["burnout_score", "engagement_score", "manager_support_score", "overtime_hours_per_week", "work_mode"]
print(f"\n6. Leavers the stack rated <5% ({miss.sum()} rows) vs all leavers vs all stayers")
cmp = pd.DataFrame({"missed leavers": tr.loc[miss, cols[:-1]].mean(), "all leavers": tr.loc[y == 1, cols[:-1]].mean(),
                    "all stayers": tr.loc[y == 0, cols[:-1]].mean()}).round(2)
print(cmp.to_string())
print("   onsite share:", {k: round(float((tr.loc[m, "work_mode"] == "Onsite").mean()), 3)
                         for k, m in [("missed", miss), ("leavers", y == 1), ("stayers", y == 0)]})
