"""NVIDIA Kumo Tabular on fold 0, on a Modal GPU, with growing numbers of training rows.

  modal run src/kumo/modal_kumo.py --sizes 20000 --estimators 1
Fold 0 labels never leave this computer: predictions come back and are scored by score_kumo.py."""
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
GPU = os.environ.get("KUMO_GPU", "H100")
app = modal.App("tabpfn-aoc-kumo")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("structured-data-models", "pandas", "numpy", "cuda-bindings")
)
if modal.is_local():
    image = image.add_local_file(ROOT / "data/kumo/context.csv.gz", "/d/context.csv.gz").add_local_file(ROOT / "data/kumo/query.csv.gz", "/d/query.csv.gz")
weights = modal.Volume.from_name("tabpfn-aoc-kumo-weights", create_if_missing=True)


@app.function(image=image, gpu=GPU, memory=32768, timeout=900, retries=0, max_containers=3, volumes={"/w": weights})
def run(n: int, estimators: int, size: str):
    os.environ["HF_HOME"] = "/w"
    import time
    import numpy as np, pandas as pd, torch, sdm

    c = pd.read_csv("/d/context.csv.gz"); q = pd.read_csv("/d/query.csv.gz")
    if n < len(c): c = c.sample(n, random_state=0).reset_index(drop=True)
    y = c.pop("attrition"); k = len(c)
    X = pd.concat([c, q[c.columns]], ignore_index=True)
    X["attrition"] = list(y) + ["No"] * len(q)  # placeholder for query rows, never passed to the model
    st = sdm.infer_stypes(X, overrides={"attrition": "categorical"})
    print({a: str(b) for a, b in st.items()}, flush=True)
    t = sdm.TableTensor.from_pandas(df=X, stypes=st, device="cuda")
    m = sdm.models.KumoTabular(task="classification", size=size, device="cuda"); weights.commit()
    g = torch.Generator("cuda").manual_seed(0)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for off in (None, "cpu"):
            try:
                t0 = time.time()
                m.fit(t[:k].drop_columns("attrition"), t[:k, "attrition"], num_estimators=estimators, generator=g, offload=off)
                torch.cuda.synchronize(); tf = time.time() - t0; break
            except torch.cuda.OutOfMemoryError:
                print("out of GPU memory with offload =", off, flush=True); torch.cuda.empty_cache()
                if off: raise
        P, t0 = [], time.time()
        for i in range(k, len(X), 8192):
            o = m.predict(t[i:i + 8192].drop_columns("attrition")).to_pandas()
            P.append(o)
            if i == k: print("output", list(o.columns), o.shape, "first batch %.1fs" % (time.time() - t0), flush=True)
    P = pd.concat(P, ignore_index=True)
    info = dict(n=k, estimators=estimators, size=size, offload=off, fit_s=round(tf, 1), pred_s=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), columns=list(P.columns))
    return P.to_numpy(dtype="float64"), info


@app.local_entrypoint()
def main(sizes: str = "20000", estimators: int = 1, size: str = "large"):
    import json
    import numpy as np
    jobs = [(int(s), estimators, size) for s in sizes.split(",")]
    for j, r in zip(jobs, run.starmap(jobs, return_exceptions=True)):
        if isinstance(r, BaseException): print("FAILED", j, repr(r)[:600]); continue
        P, info = r; f = ROOT / f"data/kumo/fold0_{size}_{info['n']}_e{estimators}"
        np.save(f"{f}.npy", P); Path(f"{f}.json").write_text(json.dumps(info)); print(info, flush=True)
