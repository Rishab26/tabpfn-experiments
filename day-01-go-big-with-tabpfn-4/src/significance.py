"""Is the gain from more rows real? Paired, drive-level bootstrap on saved predictions.

For each bootstrap round we resample *whole drives* (a failing drive contributes up
to 30 correlated rows) and score every model on the same resample. That gives
  * a 95% CI for each model's PR-AUC, ROC AUC and recall at the 0.1% / 1% alert rates
  * a 95% CI for the *difference* between two runs (e.g. TabPFN-4 10M minus 100k);
    if it excludes 0, the gain is not explained by which drives landed in the test month.
For flights the same is done for MAE, resampling flights. No API calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data"
N_BOOT = 1000


def recall_at(y, p, w, rate):
    order = np.argsort(-p)
    cw = np.cumsum(w[order])
    k = np.searchsorted(cw, rate * w.sum()) + 1
    top = order[:k]
    return (y[top] * w[top]).sum() / (y * w).sum()


def clf_metrics(y, p, w):
    return {"pr_auc": metrics.average_precision_score(y, p, sample_weight=w),
            "roc_auc": metrics.roc_auc_score(y, p, sample_weight=w),
            "recall@0.1%": recall_at(y, p, w, 0.001),
            "recall@1%": recall_at(y, p, w, 0.01)}


def boot(runs, y, w, groups, fn):
    """runs: {name: pred}. Returns {name: {metric: [values]}} over shared resamples."""
    uniq, inv = np.unique(groups, return_inverse=True)
    idx = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(0)
    out = {k: {} for k in runs}
    for _ in range(N_BOOT):
        ix = np.concatenate([idx[i] for i in rng.integers(0, len(uniq), len(uniq))])
        for k, p in runs.items():
            for m, v in fn(y[ix], p[ix], w[ix]).items():
                out[k].setdefault(m, []).append(v)
    return out


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    rows, diffs = [], []

    # ---- hard drives ----
    te = pd.read_parquet(DATA / "backblaze" / "test.parquet")
    y, w, g = te.fail30.to_numpy(), te.weight.astype(float).to_numpy(), te["group"].to_numpy()
    names = {f"{m} {n}": RES / f"pred_backblaze_{m}_{n}.npy"
             for m, sizes in {"v4": [100_000, 300_000, 1_000_000, 10_000_000],
                              "v3.5": [100_000, 1_000_000],
                              "lgbm-tuned": [100_000, 1_000_000, 10_000_000]}.items()
             for n in sizes}
    runs = {k: np.load(f).astype(float) for k, f in names.items() if f.exists()}
    bs = boot(runs, y, w, g, clf_metrics)
    for k, p in runs.items():
        point = clf_metrics(y, p, w)
        for m, v in point.items():
            lo, hi = ci(bs[k][m])
            rows.append(dict(dataset="backblaze", run=k, metric=m, value=v, ci_lo=lo, ci_hi=hi))
    pairs = [("v4 10000000", "v4 100000"), ("v4 10000000", "v4 1000000"),
             ("v4 1000000", "v4 100000"), ("v4 100000", "v3.5 1000000"),
             ("v4 10000000", "lgbm-tuned 1000000"), ("v4 1000000", "v3.5 1000000")]
    for a, b in pairs:
        if a in bs and b in bs:
            for m in bs[a]:
                d = np.array(bs[a][m]) - np.array(bs[b][m])
                diffs.append(dict(dataset="backblaze", a=a, b=b, metric=m,
                                  diff=clf_metrics(y, runs[a], w)[m] - clf_metrics(y, runs[b], w)[m],
                                  ci_lo=ci(d)[0], ci_hi=ci(d)[1], share_a_better=float((d > 0).mean())))

    # ---- flights (MAE; lower is better) ----
    ft = pd.read_parquet(DATA / "flights" / "test.parquet")
    yf = ft.arr_delay.to_numpy()
    fnames = {"v4 1000000 median": "pred_flights_v4_1000000_main-output_median.npy",
              "v4 10000000 median": "pred_flights_v4_10000000_main-output_median.npy",
              "v4 1000000": "pred_flights_v4_1000000.npy",
              "v4 10000000": "pred_flights_v4_10000000.npy",
              "v4 100000": "pred_flights_v4_100000.npy",
              "lgbm 10000000": "pred_flights_lgbm_10000000.npy"}
    fr = {k: np.load(RES / f).astype(float) for k, f in fnames.items() if (RES / f).exists()}
    mae = lambda yy, p, ww: {"mae": np.abs(p - yy).mean()}  # noqa: E731
    fb = boot(fr, yf, np.ones(len(yf)), np.arange(len(yf)), mae)
    for k, p in fr.items():
        lo, hi = ci(fb[k]["mae"])
        rows.append(dict(dataset="flights", run=k, metric="mae", value=np.abs(p - yf).mean(),
                         ci_lo=lo, ci_hi=hi))
    for a, b in [("v4 10000000 median", "v4 1000000 median"), ("v4 10000000", "v4 1000000"),
                 ("v4 10000000 median", "lgbm 10000000"), ("v4 1000000 median", "lgbm 10000000")]:
        if a in fb and b in fb:
            d = np.array(fb[a]["mae"]) - np.array(fb[b]["mae"])
            diffs.append(dict(dataset="flights", a=a, b=b, metric="mae",
                              diff=np.abs(fr[a] - yf).mean() - np.abs(fr[b] - yf).mean(),
                              ci_lo=ci(d)[0], ci_hi=ci(d)[1], share_a_better=float((d < 0).mean())))

    r, d = pd.DataFrame(rows), pd.DataFrame(diffs)
    r.to_csv(RES / "significance_ci.csv", index=False)
    d.to_csv(RES / "significance_paired.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(r.to_string(index=False))
        print()
        print(d.to_string(index=False))


if __name__ == "__main__":
    main()
