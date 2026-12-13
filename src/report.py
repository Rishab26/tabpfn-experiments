"""Turn results/results.jsonl into plots and a Markdown summary table, and
splice the table into README.md between the RESULTS markers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# Reference categorical palette, first three slots (validated all-pairs for CVD).
STYLE = {
    "v4":   dict(label="TabPFN-4",   color="#2a78d6", marker="o"),
    "v3.5": dict(label="TabPFN-3.5", color="#eb6834", marker="s"),
    "lgbm": dict(label="LightGBM",   color="#1baf7a", marker="^"),
    "lgbm-tuned": dict(label="LightGBM (tuned)", color="#1baf7a", marker="^"),
    "v4-median": dict(label="TabPFN-4, median", color="#2a78d6", marker="o", ls=":"),
}
# Reference-only series: drawn thin, dashed and neutral so they don't compete.
REFERENCE = dict(color="#8a8984", lw=1.2, ls="--", ms=5)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METRICS = {
    "flights":   [("mae", "MAE, minutes (lower is better)", "mae_ci95"),
                  ("rmse", "RMSE, minutes (lower is better)", None)],
    "backblaze": [("roc_auc", "ROC AUC (higher is better)", "roc_auc_ci95"),
                  ("pr_auc", "Precision-recall AUC: finding the rare failures (higher is better)", None)],
}
TITLES = {"flights": "Flight arrival delay, Sept 2026 (regression)",
          "backblaze": "Hard drive fails within 30 days, Aug 2026 (classification)"}


def load() -> pd.DataFrame:
    rows = [json.loads(l) for l in (RES / "results.jsonl").read_text().splitlines()]
    df = pd.DataFrame([r for r in rows if r.get("ok")])
    if "variant" not in df:
        df["variant"] = None
    # Median-output reruns become their own series ("v4-median"), scored on the median.
    med = df[df.variant == "main-output"].copy()
    if not med.empty:
        med["model"] = med.model + "-median"
        for k in ("mae", "mae_ci95", "rmse", "r2"):
            med[k] = med[f"median_{k}"]
    df = pd.concat([df[df.variant.isna()], med], ignore_index=True)
    # keep the latest successful run per (dataset, model, size)
    return df.sort_values("started_utc").groupby(["dataset", "model", "train_rows"]).tail(1)


def human(n: int) -> str:
    return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k"


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def place_labels(ax, labels, min_gap_px=13):
    """Direct end-of-line labels, nudged apart vertically so they never overlap."""
    if not labels:
        return
    ax.figure.canvas.draw()
    pts = sorted(((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in labels))
    placed = []
    for py, x, y, t in pts:
        if placed and py - placed[-1][0] < min_gap_px:
            py = placed[-1][0] + min_gap_px
        placed.append((py, x, y, t))
    for py, x, y, t in placed:
        dy = py - ax.transData.transform((x, y))[1]
        ax.annotate(t, (x, y), xytext=(8, dy), textcoords="offset points",
                    va="center", fontsize=9, color=INK)


def series(ax, d, metric, ci):
    tuned = (d.model == "lgbm-tuned").any()
    labels = []
    for m, st in STYLE.items():
        s = d[d.model == m].sort_values("train_rows")
        if s.empty:
            continue
        x, y = s.train_rows.to_numpy(), s[metric].to_numpy()
        if m == "lgbm" and tuned:      # untuned baseline shown for transparency only
            st = dict(st, label="LightGBM (default settings)", **REFERENCE)
            ax.plot(x, y, color=st["color"], lw=st["lw"], ls=st["ls"], marker=st["marker"],
                    ms=st["ms"], label=st["label"], zorder=2)
            continue
        ax.plot(x, y, color=st["color"], lw=2, ls=st.get("ls", "-"), marker=st["marker"],
                ms=7, mec=SURFACE, mew=1.5, label=st["label"], zorder=3)
        if ci and ci in s:
            lo = [c[0] for c in s[ci]]
            hi = [c[1] for c in s[ci]]
            ax.fill_between(x, lo, hi, color=st["color"], alpha=0.12, lw=0, zorder=2)
        labels.append((x[-1], y[-1], f"{st['label']}  {y[-1]:.3g}"))
    sizes = sorted(d.train_rows.unique())
    ax.set_xticks(sizes, [human(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlim(min(sizes) / 1.4, max(sizes) * 4.5)
    place_labels(ax, labels)


def plot_scale(df):
    for ds, mets in METRICS.items():
        d = df[df.dataset == ds]
        if d.empty:
            continue
        fig, axes = plt.subplots(1, len(mets), figsize=(6.2 * len(mets), 4.2),
                                 facecolor=SURFACE)
        for ax, (metric, label, ci) in zip(axes, mets):
            style_ax(ax)
            series(ax, d, metric, ci)
            ax.set_title(label, loc="left", fontsize=10, color=INK2)
            ax.set_xlabel("training rows in context", fontsize=9, color=INK2)
        axes[0].legend(frameon=False, fontsize=9, loc="best")
        fig.suptitle(TITLES[ds], x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(RES / f"scale_{ds}.png", dpi=160)
        plt.close(fig)


def plot_runtime(df):
    dss = [d for d in METRICS if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(6.2 * len(dss), 4.2),
                             facecolor=SURFACE, squeeze=False)
    for ax, ds in zip(axes[0], dss):
        style_ax(ax)
        ax.set_yscale("log")
        # the median rerun is the same API call as the mean one: same runtime, skip it
        d = (df[(df.dataset == ds) & (df.model != "v4-median")]
             .assign(minutes=lambda x: x.total_wall_s / 60))
        series(ax, d, "minutes", None)
        name = {"flights": "Flights", "backblaze": "Hard drives"}[ds]
        ax.set_title(f"{name}: wall-clock fit + predict, minutes (log scale)",
                     loc="left", fontsize=10, color=INK2)
        ax.set_xlabel("training rows in context", fontsize=9, color=INK2)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "runtime.png", dpi=160)
    plt.close(fig)


def server_s(r, key):
    t = r.get("server_timings")
    if not isinstance(t, dict):
        return np.nan
    part = t.get("fit" if key.startswith("fit") else "predict") or {}
    if key == "fit":
        return part.get("fit_s")
    return part.get("predict_s")


def short_hw(h: str) -> str:
    if h.startswith("Prior Labs"):
        return "Prior Labs API"
    if h.startswith("Modal"):
        cores = h.split(":")[1].split("physical")[0].strip()
        return f"Modal, {cores} cores"
    return h


def table(df) -> str:
    out = []
    for ds, mets in METRICS.items():
        d = df[df.dataset == ds].sort_values(["model", "train_rows"])
        if d.empty:
            continue
        m0, _, ci = mets[0]
        m1 = mets[1][0]
        out.append(f"\n**{TITLES[ds]}** — test set: {int(d.test_rows.iloc[0]):,} rows\n")
        out.append(f"| model | train rows | {m0} (95% CI) | {m1} | wall time | server predict s | hardware |")
        out.append("|---|---:|---:|---:|---:|---:|---|")
        for _, r in d.iterrows():
            c = r.get(ci)
            cis = f" ({c[0]:.3f}–{c[1]:.3f})" if isinstance(c, list) else ""
            sp = server_s(r, "predict")
            out.append(
                f"| {STYLE[r.model]['label']} | {int(r.train_rows):,} | {r[m0]:.3f}{cis} | "
                f"{r[m1]:.3f} | {r.total_wall_s / 60:.1f} min | "
                f"{'' if sp is None or pd.isna(sp) else f'{sp:.0f}'} | {short_hw(r.hardware)} |")
    return "\n".join(out) + "\n"


def main():
    df = load()
    plot_scale(df)
    plot_runtime(df)
    md = table(df)
    (RES / "summary.md").write_text(md)
    readme = ROOT / "README.md"
    if readme.exists():
        txt = readme.read_text()
        new = re.sub(r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)",
                     lambda m: f"{m.group(1)}\n{md}\n{m.group(2)}", txt, flags=re.S)
        readme.write_text(new)
    print(md)


if __name__ == "__main__":
    main()
