"""Run the scale sweep: TabPFN-4, TabPFN-3.5 (Prior Labs API) and LightGBM
(local) on nested random subsamples of each training pool, scored on a fixed
held-out test set from a later period.

Results are appended to results/results.jsonl. Finished runs are skipped, so
the command is safe to re-run after an interruption.

  python src/run.py --estimate                  # price every planned API run; spends nothing
  python src/run.py                             # run the default plan
  python src/run.py --datasets flights --models lgbm
  python src/run.py --datasets backblaze --models v4 --sizes 100000 10000000
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

import backblaze
import flights

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "results.jsonl"

DATASETS = {
    "flights": dict(
        task="reg", target="arr_delay", dir=flights.PROC,
        features=flights.FEATURES, cat_features=flights.CAT_FEATURES,
        description="US domestic flight arrival delay in minutes, from schedule-time features (BTS on-time data)",
    ),
    "backblaze": dict(
        task="clf", target="fail30", dir=backblaze.PROC,
        features=backblaze.FEATURES, cat_features=backblaze.CAT_FEATURES,
        description="Hard drive fails within the next 30 days, from daily SMART telemetry (Backblaze Drive Stats)",
    ),
}

# TabPFN-3.5 stops at 1M (server limit 1.1M rows); TabPFN-4 goes to the full
# 10M pool. LightGBM is local and free, so it gets every size.
PLAN = {
    "v4": [100_000, 300_000, 1_000_000, 10_000_000],
    "v3.5": [100_000, 1_000_000],
    "lgbm": [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000],
    "lgbm-tuned": [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000],
}
N_BOOT = 1000


def load(ds: dict, size: int):
    cols = ds["features"] + [ds["target"], "perm_rank"]
    pool = pd.read_parquet(ds["dir"] / "train_pool.parquet", columns=cols)
    tr = pool[pool.perm_rank < size]
    te = pd.read_parquet(ds["dir"] / "test.parquet")
    w = te["weight"].astype(float).to_numpy() if "weight" in te else np.ones(len(te))
    g = te["group"].to_numpy() if "group" in te else np.arange(len(te))
    return (tr[ds["features"]], tr[ds["target"]].to_numpy(),
            te[ds["features"]], te[ds["target"]].to_numpy(), w, g)


def recall_at_alert_rate(y, p, w, rate=0.01):
    """Share of true positives caught if we flag the top `rate` of (weighted) rows."""
    order = np.argsort(-p)
    cw = np.cumsum(w[order])
    flagged = order[cw <= rate * w.sum()]
    return float((y[flagged] * w[flagged]).sum() / (y * w).sum())


def point_metrics(task, y, pred, w) -> dict:
    if task == "clf":
        return {
            "roc_auc": metrics.roc_auc_score(y, pred, sample_weight=w),
            "pr_auc": metrics.average_precision_score(y, pred, sample_weight=w),
            "log_loss": metrics.log_loss(y, np.clip(pred, 1e-6, 1 - 1e-6), sample_weight=w),
            "brier": metrics.brier_score_loss(y, pred, sample_weight=w),
            "recall_at_1pct": recall_at_alert_rate(y, pred, w, 0.01),
        }
    return {
        "rmse": float(np.sqrt(metrics.mean_squared_error(y, pred, sample_weight=w))),
        "mae": metrics.mean_absolute_error(y, pred, sample_weight=w),
        "r2": metrics.r2_score(y, pred, sample_weight=w),
    }


def score(task, y, pred, w, groups) -> dict:
    """Point metrics plus 95% bootstrap CIs, resampling whole groups (drives)
    so that many correlated rows from one failing drive don't fake precision."""
    out = point_metrics(task, y, pred, w)
    key = "roc_auc" if task == "clf" else "mae"
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_group = np.split(np.argsort(inv), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([idx_by_group[i] for i in pick])
        if task == "clf" and y[ix].min() == y[ix].max():
            continue
        vals.append(point_metrics(task, y[ix], pred[ix], w[ix])[key] if task == "reg"
                    else metrics.roc_auc_score(y[ix], pred[ix], sample_weight=w[ix]))
    out[f"{key}_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    return out


def run_tabpfn(model, ds, Xtr, ytr, Xte, n_estimators, reg_output="mean"):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor
    cls = TabPFNClassifier if ds["task"] == "clf" else TabPFNRegressor
    cat_idx = [ds["features"].index(c) for c in ds["cat_features"]]
    est = cls.create_default_for_version(model, n_estimators=n_estimators,
                                         categorical_features_indices=cat_idx)
    t0 = time.perf_counter()
    est.fit(Xtr, ytr, description=ds["description"])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    aux = {}
    if ds["task"] == "clf":
        pred = est.predict_proba(Xte)[:, 1]
    elif reg_output == "main":
        # One call returns mean, median, mode and quantiles of the predicted distribution.
        out = est.predict(Xte, output_type="main")
        import pickle  # keep the raw paid response before touching it
        with open(RESULTS.parent / f"raw_{model}_{len(Xtr)}_main.pkl", "wb") as f:
            pickle.dump(out, f)
        pred = np.asarray(out["mean"])
        aux = {k: np.asarray(v) for k, v in out.items() if k in ("median", "mode")}
        if "quantiles" in out:
            aux["quantiles"] = np.stack([np.asarray(q) for q in out["quantiles"]])
    else:
        pred = est.predict(Xte)
    t_pred = time.perf_counter() - t0
    meta = dict(getattr(est, "_last_meta", {}) or {})
    return pred, t_fit, t_pred, {"server_timings": est.get_timings(), "server_meta": meta,
                                 "_aux": aux}


def run_lgbm(ds, Xtr, ytr, Xte, n_jobs=None):
    import lightgbm as lgb
    params = dict(n_estimators=3000, learning_rate=0.05, num_leaves=255,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, verbose=-1, n_jobs=n_jobs or os.cpu_count())
    m = lgb.LGBMClassifier(**params) if ds["task"] == "clf" else lgb.LGBMRegressor(**params)
    # Early stopping on a random 5% of the training rows; the test set is untouched.
    va = np.random.default_rng(0).random(len(Xtr)) < 0.05
    t0 = time.perf_counter()
    m.fit(Xtr[~va], ytr[~va], eval_set=[(Xtr[va], ytr[va])],
          categorical_feature=ds["cat_features"],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = m.predict_proba(Xte)[:, 1] if ds["task"] == "clf" else m.predict(Xte)
    t_pred = time.perf_counter() - t0
    return pred, t_fit, t_pred, {"best_iteration": m.best_iteration_}


TUNE_GRID = [dict(num_leaves=nl, min_child_samples=mcs)
             for nl in (15, 63, 255) for mcs in (100, 1000)]


def run_lgbm_tuned(ds, Xtr, ytr, Xte, dates, val_from, n_jobs=None):
    """LightGBM with settings chosen on a time-based validation slice of the
    *training* rows (dates >= val_from), then refit on all training rows.
    Early stopping on average precision, which suits a 0.1% positive class."""
    import lightgbm as lgb
    base = dict(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                verbose=-1, n_jobs=n_jobs or os.cpu_count())
    Model = lgb.LGBMClassifier if ds["task"] == "clf" else lgb.LGBMRegressor
    metric = "average_precision" if ds["task"] == "clf" else "l1"
    va = np.asarray(dates >= np.datetime64(val_from))
    t0 = time.perf_counter()
    trials = []
    for cfg in TUNE_GRID:
        m = Model(n_estimators=3000, metric=metric, **base, **cfg)
        m.fit(Xtr[~va], ytr[~va], eval_set=[(Xtr[va], ytr[va])],
              categorical_feature=ds["cat_features"],
              callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False)])
        score_ = m.best_score_["valid_0"][metric]
        trials.append(dict(cfg, best_iteration=m.best_iteration_, val_score=score_))
    best = (max if ds["task"] == "clf" else min)(trials, key=lambda t: t["val_score"])
    rounds = max(20, int(best["best_iteration"] / (1 - va.mean())))  # scale to full data
    m = Model(n_estimators=rounds, **base, num_leaves=best["num_leaves"],
              min_child_samples=best["min_child_samples"])
    m.fit(Xtr, ytr, categorical_feature=ds["cat_features"])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = m.predict_proba(Xte)[:, 1] if ds["task"] == "clf" else m.predict(Xte)
    t_pred = time.perf_counter() - t0
    return pred, t_fit, t_pred, {"tuning_trials": trials, "chosen": best,
                                 "final_rounds": rounds}


def done_keys() -> set:
    if not RESULTS.exists():
        return set()
    return {(r["dataset"], r["model"], r["train_rows"], r.get("variant"))
            for r in map(json.loads, RESULTS.read_text().splitlines()) if r.get("ok")}


def hardware(model: str) -> str:
    if model == "lgbm":
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                    if l.startswith("model name")), platform.machine())
        return f"local CPU: {cpu}, {os.cpu_count()} threads"
    return "Prior Labs API (server-side GPU; type not reported by the API)"


def credits_used():
    """Credits used this period, parsed from the API's usage message."""
    import re
    from tabpfn_client import get_api_usage
    try:
        m = re.search(r"used ([\d,]+) of", get_api_usage())
        return int(m.group(1).replace(",", "")) if m else None
    except Exception:  # noqa: BLE001
        return None


def plan(datasets, models, sizes):
    for d in datasets:
        for m in models:
            # --sizes narrows the plan; it never adds sizes a model isn't planned for
            for n in [n for n in sizes if n in PLAN[m]] if sizes else PLAN[m]:
                yield d, m, n


def estimate(datasets, models, sizes, n_estimators):
    from tabpfn_client import estimate_cost
    total = 0.0
    print(f"{'dataset':10} {'model':5} {'rows':>11} {'test':>8}  credits")
    for d, m, n in plan(datasets, [m for m in models if m != "lgbm"], sizes):
        ds = DATASETS[d]
        n_test = len(pd.read_parquet(ds["dir"] / "test.parquet", columns=[ds["target"]]))
        shape = lambda k: np.empty((k, len(ds["features"])))  # noqa: E731 — only .shape is sent
        c = estimate_cost(shape(n), shape(n_test), model_version=m,
                          n_estimators=n_estimators).estimated_cost
        total += c
        print(f"{d:10} {m:5} {n:>11,} {n_test:>8,}  {c:>10,.0f}")
    print(f"{'total':>37}  {total:>10,.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=["lgbm", "v4", "v3.5"])
    ap.add_argument("--sizes", nargs="+", type=int)
    ap.add_argument("--n-estimators", type=int, default=1,
                    help="TabPFN ensemble size; cost scales linearly with it")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--reg-output", choices=["mean", "main"], default="mean",
                    help="'main' also returns median/mode/quantiles (logged as variant 'main-output')")
    a = ap.parse_args()
    variant = "main-output" if a.reg_output == "main" else None

    if any(m != "lgbm" for m in a.models):
        key_file = ROOT / "tabpfn_key"
        if not os.environ.get("TABPFN_TOKEN") and key_file.exists():
            os.environ["TABPFN_TOKEN"] = key_file.read_text().strip()
        import tabpfn_client
        tabpfn_client.init()

    if a.estimate:
        return estimate(a.datasets, a.models, a.sizes, a.n_estimators)

    RESULTS.parent.mkdir(exist_ok=True)
    done = done_keys()
    for d, model, n in plan(a.datasets, a.models, a.sizes):
        if (d, model, n, variant) in done:
            print(f"skip {d} {model} {n:,} (done)")
            continue
        ds = DATASETS[d]
        Xtr, ytr, Xte, yte, w, g = load(ds, n)
        print(f"run  {d} {model} {len(Xtr):,} rows ...", flush=True)
        rec = {"dataset": d, "task": ds["task"], "model": model, "train_rows": len(Xtr),
               "test_rows": len(Xte), "n_features": len(ds["features"]),
               "hardware": hardware(model), "variant": variant,
               "started_utc": datetime.now(timezone.utc).isoformat()}
        # Score dummy predictions first, so a metrics bug can't waste a paid API call.
        score(ds["task"], yte, np.random.default_rng(0).random(len(yte)), w, g)
        try:
            if model == "lgbm":
                pred, tf, tp, extra = run_lgbm(ds, Xtr, ytr, Xte)
            else:
                pred, tf, tp, extra = run_tabpfn(model, ds, Xtr, ytr, Xte, a.n_estimators,
                                                 a.reg_output)
                rec["n_estimators"] = a.n_estimators
                rec["credits_used_after"] = credits_used()
            tag = f"_{variant}" if variant else ""
            np.save(RESULTS.parent / f"pred_{d}_{model}_{n}{tag}.npy", pred)
            aux = extra.pop("_aux", {})
            for k, v in aux.items():
                np.save(RESULTS.parent / f"pred_{d}_{model}_{n}{tag}_{k}.npy", v)
            rec.update(ok=True, fit_wall_s=tf, predict_wall_s=tp, total_wall_s=tf + tp,
                       **score(ds["task"], yte, np.asarray(pred, dtype=float), w, g), **extra)
            for k in ("median", "mode"):
                if k in aux:
                    sc = score(ds["task"], yte, aux[k].astype(float), w, g)
                    rec.update({f"{k}_{m}": v for m, v in sc.items()})
        except Exception as e:  # noqa: BLE001 — failures are recorded, not hidden
            rec.update(ok=False, error=f"{type(e).__name__}: {e}")
        print("     ", {k: v for k, v in rec.items() if k in (
            "ok", "error", "roc_auc", "roc_auc_ci95", "recall_at_1pct", "rmse", "mae",
            "mae_ci95", "total_wall_s")}, flush=True)
        with RESULTS.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    main()
