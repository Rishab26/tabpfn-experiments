"""Fold 0 scores of everything we tried -> results/scores.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = [("NVIDIA Kumo Tabular, raw columns", .83434, 2), ("Joint score alone (logistic regression)", .83557, 2), ("Average of 4 boosted-tree models", .83661, 2),
     ("002 rates from the original 5,000 rows", .83612, 1), ("001 plain TabPFN-4 (baseline)", .83639, 0), ("005 raw + simple risk score", .83654, 1),
     ("007 raw + joint score", .83658, 1), ("003 raw + value rates, pairs, risk score", .83660, 1), ("008 raw + rates, pairs, counts, joint score", .83675, 1), ("Autofit ensemble (008, 001, 003)", .83694, 1)]
C = ["#52514e", "#2a78d6", "#b5b3ab"]
f, a = plt.subplots(figsize=(9, 4.6), dpi=150)
a.axvline(.83639, color="#52514e", lw=1, ls=":", zorder=0)
for i, (n, s, c) in enumerate(R):
    a.plot(s, i, "o", ms=9, color=C[c]); a.annotate(f"{s:.5f}", (s, i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
a.set_yticks(range(len(R)), [r[0] for r in R], fontsize=9); a.set_xlim(.8340, .8374); a.set_xlabel("ROC AUC on fold 0 (139,938 rows), higher is better", fontsize=9)
f.suptitle("Autofit's steps over plain TabPFN-4 were small; other model types did not beat its ensemble", fontsize=10.5, x=.01, ha="left")
for l, c in zip(("plain TabPFN-4", "Autofit experiments", "outside Autofit"), C): a.plot([], [], "o", color=c, label=l)
a.legend(frameon=False, fontsize=8.5, loc="lower right"); a.grid(axis="x", color="#e1e0d9", lw=.7); a.set_axisbelow(True); a.tick_params(length=0, labelsize=9)
for s in a.spines.values(): s.set_visible(False)
f.tight_layout(); f.savefig("results/scores.png")
