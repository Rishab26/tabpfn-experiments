"""Shared data, folds and the joint score. Run from day-02-autofit."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

OUT = "data/trees/"
df = pd.read_csv("data/train_folds.csv")
Y = (df.attrition == "Yes").to_numpy(int)
F = df.fold.to_numpy()
cols = [c for c in df.columns if c not in ("id", "attrition", "fold")]
num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def auc(y, s):
    r = rankdata(s); m = y.sum(); n = len(y) - m
    return (r[y == 1].sum() - m * (m + 1) / 2) / m / n


def design(X, tr):
    """Integer code blocks: every exact value, plus 8 and 40 quantile bins (edges from training rows)."""
    G = []
    for c in cols:
        a, u = pd.factorize(X[c], sort=True)
        G.append((a.astype("int32"), len(u), 120.0))
        if c in num and len(u) > 15:
            v = X[c].to_numpy(float)
            for q in (8, 40):
                e = np.unique(np.quantile(v[tr], np.linspace(0, 1, q + 1)[1:-1]))
                G.append((np.searchsorted(e, v, side="right").astype("int32"), len(e) + 1, 5.0))
    return G


def joint(G, y_all, tr, ev, maxiter=80):
    """L2 logistic regression on all blocks at once, fit on `tr`; log-odds for `ev`."""
    y = y_all[tr].astype(float); C = [g[0][tr] for g in G]; K = [g[1] for g in G]
    off = np.cumsum([0] + K); L = np.concatenate([np.full(k, l) for _, k, l in G])
    n = np.concatenate([np.bincount(c, minlength=k) for c, k in zip(C, K)])
    D = 1 / np.sqrt(n * 0.11 + L); b0 = np.log(y.mean() / (1 - y.mean()))

    def f(t):
        b = D * t[1:]; e = np.full(len(y), b0 + t[0] / 250)
        for j, c in enumerate(C): e += b[off[j]:off[j + 1]][c]
        r = 1 / (1 + np.exp(-e)) - y
        g = np.concatenate([np.bincount(c, r, minlength=k) for c, k in zip(C, K)]) + L * b
        return np.logaddexp(0, e).sum() - (y * e).sum() + 0.5 * (L * b * b).sum(), np.r_[r.sum() / 250, D * g]

    t = minimize(f, np.zeros(off[-1] + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=20)).x
    b = D * t[1:]; e = np.full(int(ev.sum()), b0 + t[0] / 250)
    for j, g in enumerate(G): e += b[off[j]:off[j + 1]][g[0][ev]]
    return e
