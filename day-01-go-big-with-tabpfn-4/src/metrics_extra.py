"""Extra metrics from saved predictions (results/pred_*.npy). No API calls.

Flights (regression)
  mae, rmse, r2, median_ae      usual error measures, minutes
  within_15                     share of flights predicted within ±15 min
  auc_late15                    ROC AUC of the predicted delay for "arrived 15+ min late"
  spearman                      rank correlation of predicted vs actual delay
  mae_rare / mae_common         MAE on routes that are rare / common in the 10M pool
                                (rare = fewer than 1,000 flights in 10M, i.e. <10 in a 100k sample)

Backblaze (classification; negatives weighted to the true base rate)
  roc_auc, pr_auc, log_loss, brier, ece   ranking, precision-recall, probability quality
  recall@0.1% / 1% / 5%         share of pre-failure drive-days caught at that alert rate
  precision@1%                  of the flagged drive-days, share that really precede a failure
  drives_caught_7d@1%           share of failing drives flagged at least once 7+ days before
                                they failed, at the 1% alert threshold (the ops view)
  auc_rare_models               ROC AUC on drive models with <100k rows in the 10M pool
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data"


def threshold_at_rate(p, w, rate):
    order = np.argsort(-p)
    cw = np.cumsum(w[order]) / w.sum()
    k = max(1, np.searchsorted(cw, rate))
    return p[order][k - 1]


def ece(y, p, w, bins=15):
    """Weighted expected calibration error with equal-mass bins."""
    order = np.argsort(p)
    y, p, w = y[order], p[order], w[order]
    edges = np.searchsorted(np.cumsum(w) / w.sum(), np.linspace(0, 1, bins + 1)[1:-1])
    err = 0.0
    for idx in np.split(np.arange(len(p)), edges):
        if len(idx):
            ww = w[idx].sum()
            err += ww * abs(np.average(y[idx], weights=w[idx]) - np.average(p[idx], weights=w[idx]))
    return err / w.sum()


def flights_metrics(pred, te, route_count):
    y = te.arr_delay.to_numpy()
    err = np.abs(pred - y)
    rare = te.route.map(route_count).fillna(0).to_numpy() < 1000
    return {
        "mae": err.mean(), "rmse": float(np.sqrt(((pred - y) ** 2).mean())),
        "r2": metrics.r2_score(y, pred), "median_ae": float(np.median(err)),
        "within_15": float((err <= 15).mean()),
        "auc_late15": metrics.roc_auc_score(y >= 15, pred),
        "spearman": float(spearmanr(pred, y).statistic),
        "mae_rare": err[rare].mean(), "mae_common": err[~rare].mean(),
        "n_rare": int(rare.sum()),
    }


def backblaze_metrics(pred, te, rare_model):
    y, w, p = te.fail30.to_numpy(), te.weight.astype(float).to_numpy(), pred
    out = {
        "roc_auc": metrics.roc_auc_score(y, p, sample_weight=w),
        "pr_auc": metrics.average_precision_score(y, p, sample_weight=w),
        "log_loss": metrics.log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w),
        "brier": metrics.brier_score_loss(y, p, sample_weight=w),
        "ece": ece(y, p, w),
    }
    for rate in (0.001, 0.01, 0.05):
        t = threshold_at_rate(p, w, rate)
        flag = p >= t
        out[f"recall@{rate:.1%}"] = float((y * w * flag).sum() / (y * w).sum())
        if rate == 0.01:
            out["precision@1.0%"] = float((y * w * flag).sum() / (w * flag).sum())
            early = (te.days_to_fail >= 7) & flag
            failing = te.loc[y == 1, "group"].unique()
            caught = te.loc[early & (y == 1), "group"].unique()
            out["drives_caught_7d@1%"] = len(caught) / len(failing)
    m = rare_model
    if y[m].min() != y[m].max():
        out["auc_rare_models"] = metrics.roc_auc_score(y[m], p[m], sample_weight=w[m])
    out["n_rare_model_pos"] = int(y[m].sum())
    return out


def load_flights():
    te = pd.read_parquet(DATA / "flights" / "test.parquet")
    pool = pd.read_parquet(DATA / "flights" / "train_pool.parquet", columns=["origin", "dest"])
    route_count = (pool.origin.astype(str) + "-" + pool.dest.astype(str)).value_counts()
    te["route"] = te.origin.astype(str) + "-" + te.dest.astype(str)
    return te, route_count


def load_backblaze():
    import duckdb
    te = pd.read_parquet(DATA / "backblaze" / "test.parquet")
    fails = duckdb.sql(f"""SELECT serial_number AS "group", min(date) AS fail_date
        FROM read_parquet('{DATA}/backblaze/days/*.parquet') WHERE failure = 1 GROUP BY 1""").df()
    te = te.merge(fails, on="group", how="left")
    te["days_to_fail"] = (pd.to_datetime(te.fail_date) - pd.to_datetime(te.date)).dt.days
    model_rows = pd.read_parquet(DATA / "backblaze" / "train_pool.parquet",
                                 columns=["model"]).model.value_counts()
    rare = te.model.map(model_rows).fillna(0).to_numpy() < 100_000
    return te, rare


def main():
    runs = {}
    for l in (RES / "results.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r.get("ok"):
            runs[(r["dataset"], r["model"], r["train_rows"])] = r
    rows = []
    fl = bb = None
    for (ds, model, n) in sorted(runs):
        f = RES / f"pred_{ds}_{model}_{n}.npy"
        if not f.exists():
            continue
        pred = np.load(f).astype(float)
        if ds == "flights":
            fl = fl or load_flights()
            m = flights_metrics(pred, *fl)
        else:
            bb = bb or load_backblaze()
            m = backblaze_metrics(pred, *bb)
        rows.append({"dataset": ds, "model": model, "train_rows": n, **m})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "extra_metrics.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.4f}".format):
        for ds, d in df.groupby("dataset"):
            print(f"\n== {ds} ==")
            print(d.dropna(axis=1, how="all").drop(columns="dataset").to_string(index=False))


if __name__ == "__main__":
    main()
