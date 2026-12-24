"""Pick rounds on folds 1-4, report fold 0 and all folds, then blend. Usage: score.py model..."""
import os, sys, glob, itertools
from common import *
from sklearn.linear_model import LogisticRegression

def comp(y, s):
    a, b = s[y == 1], s[y == 0]; m, n = len(a), len(b); r = rankdata(np.r_[a, b])
    return (r[:m] - rankdata(a)) / n, 1 - (r[m:] - rankdata(b)) / m
def diff(y, u, v):
    a, b = comp(y, u); c, e = comp(y, v); p, q = a - c, b - e
    return p.mean(), np.sqrt(p.var() / len(p) + q.var() / len(q))

P = {"joint alone": np.empty(len(Y))}
for k in range(5): P["joint alone"][F == k] = np.load(f"{OUT}init_{k}_{k}.npy")
for n in sys.argv[1:]:
    C = [np.load(f"{OUT}curve_{n}_{k}.npy") for k in range(5)]
    c = np.array([[auc(Y[F == k], q) for q in C[k]] for k in range(1, 5)]).mean(0); i = int(c.argmax())
    P[n] = np.empty(len(Y))
    for k in range(5): P[n][F == k] = C[k][i]
    print(f"{n}: rounds {(i + 1) * 50} of {len(c) * 50}")
def row(n, s):
    a = [auc(Y[F == k], s[F == k]) for k in range(5)]; print(f"{n:34s} fold0 {a[0]:.5f}  mean of 5 {np.mean(a):.5f}")
for n, s in P.items(): row(n, s)
B = np.mean([P[n] for n in sys.argv[1:]], 0); row("average of trees", B)

W = os.path.expanduser("~") + "/.autofit/sessions/711d6e/work/experiments_686efc/"; T = {}
for k in ("001", "003", "008"):
    d = glob.glob(W + k + "*")[0]; I = np.load(d + "/oof_indices.npy").squeeze()
    q = np.clip(np.load(d + "/oof_probas.npy").squeeze()[:, 1].astype(float), 1e-6, 1 - 1e-6); T[k] = np.log(q / (1 - q))
y = Y[I]; t = (T["001"] + T["003"] + 2 * T["008"]) / 4
print("TabPFN blend fold0 %.5f" % auc(y, t))
for n, s in (("trees minus TabPFN blend", B[I]), ("50/50 trees+TabPFN minus TabPFN", (B[I] + t) / 2)):
    print(n, "%.5f %+.5f ± %.5f" % (auc(y, s), *diff(y, s, t)))
z = np.load("data/bank/stack/stack_oof_logit.npy").astype(float); row("393-model stack (reference only)", z)
