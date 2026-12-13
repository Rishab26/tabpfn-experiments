"""Run the LightGBM baselines on Modal instead of the local CPU.

Each (dataset, size) trains in its own container, all in parallel, so the
timings are not disturbed by each other. Training and prediction happen in
the container; scoring happens locally with the same code as every other run
(run.score), and results land in results/results.jsonl like any other run.

  modal run src/modal_lgbm.py                     # every planned LightGBM run not yet done
  modal run src/modal_lgbm.py --datasets backblaze --sizes 10000000
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import modal

import os

# Modal physical cores / RAM per container. Override when big machines are scarce,
# e.g. LGBM_CPU=8 LGBM_MEM_MB=16384 modal run src/modal_lgbm.py
CPU = int(os.environ.get("LGBM_CPU", 16))
MEMORY_MB = int(os.environ.get("LGBM_MEM_MB", 32_768))
ROOT = Path(__file__).resolve().parents[1]

app = modal.App("tabpfn-aoc-lgbm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("lightgbm==4.7.0", "pandas==2.3.3", "pyarrow==25.0.1",
                    "scikit-learn==1.9.0", "duckdb==2.0.1", "requests==2.34.2")
    .add_local_python_source("run", "flights", "backblaze")
)
volume = modal.Volume.from_name("tabpfn-aoc-data", create_if_missing=True)


@app.function(image=image, cpu=CPU, memory=MEMORY_MB, volumes={"/data": volume},
              timeout=4 * 3600)
def fit_predict(dataset: str, size: int, cpu: int = CPU, mem_mb: int = MEMORY_MB):
    import time

    import run

    ds = dict(run.DATASETS[dataset], dir=Path("/data") / dataset)
    t0 = time.perf_counter()
    Xtr, ytr, Xte, *_ = run.load(ds, size)
    load_s = time.perf_counter() - t0
    pred, tf, tp, extra = run.run_lgbm(ds, Xtr, ytr, Xte, n_jobs=cpu)
    model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), "not reported")
    hw = f"Modal container: {cpu} physical cores (CPU model: {model}), {mem_mb // 1024} GB RAM"
    return pred, tf, tp, dict(extra, data_load_s=load_s), hw


@app.function(image=image, cpu=CPU, memory=MEMORY_MB, volumes={"/data": volume},
              timeout=6 * 3600)
def fit_predict_tuned(dataset: str, size: int, val_from: str, cpu: int = CPU,
                      mem_mb: int = MEMORY_MB):
    import pandas as pd

    import run

    ds = dict(run.DATASETS[dataset], dir=Path("/data") / dataset)
    Xtr, ytr, Xte, *_ = run.load(ds, size)
    pool = pd.read_parquet(ds["dir"] / "train_pool.parquet", columns=["date", "perm_rank"])
    dates = pool.loc[pool.perm_rank < size, "date"].to_numpy()
    pred, tf, tp, extra = run.run_lgbm_tuned(ds, Xtr, ytr, Xte, dates, val_from, n_jobs=cpu)
    model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), "not reported")
    hw = f"Modal container: {cpu} physical cores (CPU model: {model}), {mem_mb // 1024} GB RAM"
    return pred, tf, tp, extra, hw


@app.local_entrypoint()
def main(datasets: str = "flights,backblaze", sizes: str = "", tuned: bool = False,
         val_from: str = "2026-06-01"):
    import numpy as np

    import run

    # Upload the built tables once; later runs reuse the volume.
    have = {e.path for e in volume.listdir("/", recursive=True)}
    with volume.batch_upload(force=True) as up:
        for d in datasets.split(","):
            for f in ("train_pool.parquet", "test.parquet"):
                if f"{d}/{f}" not in have:
                    print(f"uploading {d}/{f}")
                    up.put_file(str(run.DATASETS[d]["dir"] / f), f"/{d}/{f}")

    wanted = [int(s) for s in sizes.split(",") if s] or None
    done = run.done_keys()
    name = "lgbm-tuned" if tuned else "lgbm"
    jobs = [(d, n) for d, _, n in run.plan(datasets.split(","), [name], wanted)
            if (d, name, n, None) not in done]
    print(f"{len(jobs)} {name} runs on Modal: {jobs}")

    if tuned:
        outputs = list(fit_predict_tuned.starmap([(d, n, val_from, CPU, MEMORY_MB) for d, n in jobs],
                                                 return_exceptions=True))
    else:
        outputs = list(fit_predict.starmap([(d, n, CPU, MEMORY_MB) for d, n in jobs],
                                           return_exceptions=True))  # wait for all
    for (d, n), out in zip(jobs, outputs):
        ds = run.DATASETS[d]
        _, _, Xte, yte, w, g = run.load(ds, 1)  # test set only
        rec = {"dataset": d, "task": ds["task"], "model": name, "train_rows": n,
               "test_rows": len(Xte), "n_features": len(ds["features"]),
               "started_utc": datetime.now(timezone.utc).isoformat()}
        if tuned:
            rec["val_from"] = val_from
        if isinstance(out, Exception):
            rec.update(ok=False, error=f"{type(out).__name__}: {out}", hardware="Modal")
        else:
            pred, tf, tp, extra, hw = out
            np.save(run.RESULTS.parent / f"pred_{d}_{name}_{n}.npy", pred)
            rec.update(ok=True, hardware=hw, fit_wall_s=tf, predict_wall_s=tp,
                       total_wall_s=tf + tp,
                       **run.score(ds["task"], yte, np.asarray(pred, float), w, g), **extra)
        print(d, n, {k: rec.get(k) for k in ("ok", "error", "roc_auc", "mae", "total_wall_s")})
        with run.RESULTS.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
