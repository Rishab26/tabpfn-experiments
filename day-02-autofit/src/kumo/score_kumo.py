"""Score the saved fold 0 predictions, alone and mixed with the TabPFN blend and the trees."""
import os, sys, glob, json
sys.path.insert(0, "src/trees")
from common import *

def comp(y, s):
    a, b = s[y == 1], s[y == 0]; r = rankdata(np.r_[a, b]); m = len(a)
    return (r[:m] - rankdata(a)) / len(b), 1 - (r[m:] - rankdata(b)) / m
def diff(y, u, v):
    a, b = comp(y, u); c, e = comp(y, v); p, q = a - c, b - e
    return p.mean(), np.sqrt(p.var() / len(p) + q.var() / len(q))
lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
W = os.path.expanduser("~") + "/.autofit/sessions/711d6e/work/experiments_686efc/"; full = np.full(len(Y), np.nan); T = {}
for k in ("001", "003", "008"):
    d = glob.glob(W + k + "*")[0]; I = np.load(d + "/oof_indices.npy").squeeze(); z = full.copy()
    z[I] = lo(np.load(d + "/oof_probas.npy").squeeze()[:, 1].astype(float)); T[k] = z[F == 0]
y = Y[F == 0]; t = (T["001"] + T["003"] + 2 * T["008"]) / 4
print("plain TabPFN %.5f | TabPFN blend %.5f" % (auc(y, T["001"]), auc(y, t)))
for f in sorted(glob.glob("data/kumo/fold0_*.json"), key=lambda f: json.load(open(f))["n"]):
    i = json.load(open(f)); p = np.load(f[:-5] + ".npy")[:, i["columns"].index("Yes")]; assert len(p) == len(y) and np.isfinite(p).all(); s = lo(p)
    print(i["size"], i["n"], "rows, e%d" % i["estimators"], "AUC %.5f" % auc(y, s), "| vs plain TabPFN %+.5f ± %.5f" % diff(y, s, T["001"]), "| 25%% in blend %+.5f ± %.5f" % diff(y, .75 * t + .25 * s, t), "| 50%% %+.5f ± %.5f" % diff(y, (t + s) / 2, t), "| fit %ss predict %ss %sGB" % (i["fit_s"], i["pred_s"], i["peak_gb"]))
