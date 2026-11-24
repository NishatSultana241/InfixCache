#!/usr/bin/env python3
"""
Plot the multi-task evaluation runs (run_eval.sh) straight from the per-run
logs in this folder:
    <model>/<dataset>/s<seed>/c<C>/<arm>.log

Styled like results/by_dataset/new_results/plot_results_new.py (open
markers, dashed/dotted lines, top legend row, minimal spines, y from 0), but
the grid is transposed: one row per model, one column per dataset
(musique, qmsum, trec, wmt16).

Produces a PDF and a PNG of each in ./plots:

  eval_ttft.pdf      line plot, TTFT (s) vs concurrency
  eval_e2e.pdf       line plot, E2E latency (s) vs concurrency
  eval_quality.pdf   line plot, task metric vs concurrency
                     (musique F1, qmsum ROUGE-L, trec accuracy, wmt16 chrF)
  eval_cached_share.pdf          bar plot, share of prompt tokens served from
                                 cache, comparable across systems (InfixCache
                                 adds its reused infix spans; see SHARE_ARMS)
  eval_cached_tokens.pdf         bar plot, the same served-from-cache tokens as
                                 an absolute count per request
  eval_cached_tokens_legacy.pdf  bar plot, raw per-request `cached_tokens` as
                                 each engine reports it -- NOT comparable
                                 (InfixCache's infix spans are missing, LMCache
                                 counts blended tokens); reference only

Every value is the mean over seeds of the wave-2 mean, the same numbers
summarize.py reports. A system with no run for a model (EPIC: Llama-3 and
Mistral only; LMCache: Llama-3 and Qwen3 only) has no line in that row.

Run (sglang_orig env, benchmark_eval needs `datasets`):
    python plot_eval_grid.py                 # mixed layout (this folder)
    python plot_eval_grid.py after_stable    # question-after stable runs
"""

import collections
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib
import matplotlib.lines as mlines
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
# optional first argument: another results folder laid out the same way (e.g.
# after_stable/); plots then go to <folder>/plots
ROOT = (Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else HERE)
OUT_DIR = ROOT / "plots"

sys.argv =[sys.argv[0], "best", "8", "musique"]  # benchmark_eval parses argv on import
sys.path.insert(0, str(HERE.parent.parent))  # DAG_SPLICE
import benchmark_eval as be  # noqa: E402

DATASETS = ["musique", "qmsum", "trec", "wmt16"]
MODELS = [
    "Meta-Llama-3-8B-Instruct",
    #"Mistral-7B-Instruct-v0.3",
    "Qwen3-8B",
    #"Qwen2.5-14B-Instruct",
    "Qwen2.5-32B-Instruct",
    #"Mixtral-8x7B-Instruct-v0.1",
]
CONCS = [8, 16, 32, 64]

DATASET_DISPLAY = {"musique": "MuSiQue", "qmsum": "QMSum",
                   "trec": "TREC", "wmt16": "WMT16"}
MODEL_DISPLAY = {
    "Meta-Llama-3-8B-Instruct": "Llama-3-8B",
    #"Mistral-7B-Instruct-v0.3": "Mistral-7B",
    "Qwen3-8B": "Qwen3-8B",
    #"Qwen2.5-14B-Instruct": "Qwen2.5-14B",
    "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
    #"Mixtral-8x7B-Instruct-v0.1": "Mixtral-8x7B",
}
METRIC = {"musique": "F1", "qmsum": "ROUGE-L", "trec": "Accuracy", "wmt16": "chrF"}

# ---------------------------------------------------------------------------
# LAYOUT
# ---------------------------------------------------------------------------
ROW_HEIGHT = 3.6
#FIGSIZE = (20, ROW_HEIGHT * len(MODELS))

FIGSIZE = (28,3.5)
FIGSIZE_LEGEND = (28,4)
LEGEND_MODEL = "Meta-Llama-3-8B-Instruct"  # the only model with the legend
# one figure per model (one row of datasets, file suffix _<model>): FIGSIZE
# and FONT above are sized for a single row
PER_MODEL = True
FONT =  40 #22
YTICK_BINS = 4
YPAD_FRAC = 0.08

GRID_COLOR = "#D9D9D9"
SPINE_COLOR = "#4D4D4D"

# arm (log file stem) -> display name, style
SYSTEM_STYLE = {
    "best": ("InfixCache", dict(color="#1f6feb", marker="o", linestyle="-")),
    "base": ("SGLang Radix", dict(color="#e8590c", marker="s", linestyle="--")),
    #"full": ("Full recompute", dict(color="#495057", marker="v", linestyle=(0, (1, 1)))),
    "vllm_pc": ("vLLM + Prefix Cache", dict(color="#2f9e44", marker="^", linestyle="-.")),
    #"epic_cacheblend-15": ("EPIC CacheBlend 15%", dict(color="#c92a2a", marker="P", linestyle=(0, (3, 1, 1, 1)))),
    #"epic_kvlink-15": ("EPIC LegoLink 15%", dict(color="#f59f00", marker="X", linestyle=(0, (5, 2)))),
    #"lmc_blendpre-15": ("LMCache CacheBlend 15%", dict(color="#9c36b5", marker="D", linestyle=":")),
}

ARMS = list(SYSTEM_STYLE.keys())

# Arms whose cached share is comparable (summarize.py): prefix-cache hits, plus
# InfixCache's reused infix spans from its splice dump. EPIC reports no cached
# tokens; LMCache's count is blended tokens, so neither gets a share.
SHARE_ARMS = ("best", "base", "full", "vllm_pc")

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": SPINE_COLOR,
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Scoring -- same scorers as summarize.py
# ---------------------------------------------------------------------------
def chrf(hyp, ref, order=6, beta=2):
    hyp, ref = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, order + 1):
        h = collections.Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = collections.Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if h and r:
            m = sum((h & r).values())
            ps.append(m / sum(h.values())); rs.append(m / sum(r.values()))
    if not ps:
        return 0.0
    p, r = st.mean(ps), st.mean(rs)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def score(ds, pred, golds):
    lines = [l.strip() for l in pred.strip().split("\n") if l.strip()]
    if ds == "trec":
        sp = lines[0].split(":", 1)[-1].strip().strip(".").lower() if lines else ""
        return float(sp == golds[0].lower())
    if ds == "wmt16":
        sp = next((l for l in lines if not l.endswith(":")), "").split("English:", 1)[-1].strip()
        return chrf(sp, golds[0])
    if ds == "qmsum":
        return max(be.rouge_l(pred.strip(), g) for g in golds)
    return be.score_against_golds(pred, golds)["f1"]


def load(path):
    if not os.path.exists(path):
        return None
    return next((json.loads(l[13:]) for l in open(path) if l.startswith("PILOT_RESULT")), None)


def cell(model, ds, c, arm):
    """Mean over seeds of wave-2 TTFT, E2E, task metric and cached tokens;
    None if no run. Cached values are NaN for arms that don't report them."""
    ttft, e2e, metric, raw, share, total = [], [], [], [], [], []
    for sd in sorted(glob.glob(f"{ROOT}/{model}/{ds}/s*")):
        d = load(f"{sd}/c{c}/{arm}.log")
        if d is None:
            continue
        w = [r for r in d["results"] if r["wave"] == 2]
        if not w:
            continue
        ttft.append(st.mean(r["ttft_s"] for r in w))
        e2e.append(st.mean(r["latency_s"] for r in w))
        metric.append(st.mean(score(ds, r["pred"], r["golds"]) for r in w))
        if "cached_tokens" in w[0]:
            raw.append(st.mean(r.get("cached_tokens") or 0 for r in w))
        if arm in SHARE_ARMS:
            kept = {}
            if arm == "best":
                dumps = glob.glob(f"{sd}/c{c}/sglang_best/best_gpu*.jsonl")
                if dumps:
                    kept = be.compute_kept_span_tokens_by_rid(dumps[0], {r["rid"] for r in w})
            served = {r["rid"]: min(r["prompt_tokens"], (r.get("cached_tokens") or 0)
                                    + kept.get(r["rid"], 0)) for r in w}
            share.append(st.mean(served[r["rid"]] / r["prompt_tokens"] for r in w))
            total.append(st.mean(served.values()))
    if not ttft:
        return None
    return {"ttft": st.mean(ttft), "e2e": st.mean(e2e), "quality": st.mean(metric),
            "cached_raw": st.mean(raw) if raw else np.nan,
            "cached_share": st.mean(share) if share else np.nan,
            "cached_total": st.mean(total) if total else np.nan}


def load_all():
    """{(model, ds, arm): {key: [value per CONCS entry, NaN if missing]}}"""
    data = {}
    for model in MODELS:
        for ds in DATASETS:
            for arm in ARMS:
                cells = [cell(model, ds, c, arm) for c in CONCS]
                if all(x is None for x in cells):
                    continue
                data[(model, ds, arm)] = {
                    k: [x[k] if x else np.nan for x in cells]
                    for k in ("ttft", "e2e", "quality", "cached_raw", "cached_share", "cached_total")
                }
    return data


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=FONT, colors="#333333", pad=2)
    ax.locator_params(axis="y", nbins=YTICK_BINS)
    ax.margins(x=0.06)


def new_grid(ylabel_fn):
    """Y label on the left column only. When the label differs per dataset
    (the task metric), the left label says "Score" and each column title
    names its metric instead."""
    figsize = FIGSIZE_LEGEND if LEGEND_MODEL in MODELS else FIGSIZE
    fig, axes = plt.subplots(len(MODELS), len(DATASETS), figsize=figsize, squeeze=False)
    labels = {ylabel_fn(ds) for ds in DATASETS}
    per_dataset = len(labels) > 1
    ylabel = "Score" if per_dataset else labels.pop()
    """for col, ds in enumerate(DATASETS):
        title = DATASET_DISPLAY[ds] + (f"\n{ylabel_fn(ds)}" if per_dataset else "")
        axes[0][col].set_title(title, fontsize=FONT, fontweight="bold", pad=8)"""
        #axes[-1][col].set_xlabel("Concurrency", fontsize=FONT)
    for col in range(len(DATASETS)):
        axes[-1][col].set_xlabel("Concurrency", fontsize=FONT)
    for row, model in enumerate(MODELS):
        axes[row][0].set_ylabel(ylabel, fontsize=30)
        # anchored to the y label so it sits just left of it at any font size
        axes[row][0].annotate(
            MODEL_DISPLAY[model], xy=(0, 0.5), xycoords=axes[row][0].yaxis.label,
            xytext=(-12, 0), textcoords="offset points",
            rotation=90, va="center", ha="right", fontsize=FONT, fontweight="bold",
        )
    return fig, axes


def line_handle(arm):
    name, s = SYSTEM_STYLE[arm]
    return mlines.Line2D(
        [], [], color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
        markersize=11, markerfacecolor="white", markeredgewidth=2, linewidth=2.2, label=name,
    )


def plot_metric(data, key, ylabel_fn, fname, bar=False):
    """Line plot vs concurrency, or grouped bars (one per system) per
    concurrency level with bar=True."""
    fig, axes = new_grid(ylabel_fn)
    present = set()
    for row, model in enumerate(MODELS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row][col]
            style_axes(ax)
            if bar:
                ax.grid(False)
                ax.grid(axis="y", color=GRID_COLOR, linewidth=1, zorder=0)
            series = []
            for arm in ARMS:
                if (model, ds, arm) not in data:
                    continue
                y = np.asarray(data[(model, ds, arm)][key], dtype=float)
                if np.all(np.isnan(y)) or (bar and np.nansum(y) == 0):
                    continue  # an all-zero bar group (full recompute) only wastes width
                series.append((arm, y))
                present.add(arm)
            if not series:
                ax.axis("off")
                continue
            if bar:
                # NaN heights leave a gap rather than a zero bar
                x = np.arange(len(CONCS))
                width = 0.8 / len(series)
                for i, (arm, y) in enumerate(series):
                    ax.bar(x + (i - (len(series) - 1) / 2) * width, y, width,
                           color=SYSTEM_STYLE[arm][1]["color"], zorder=3)
                ax.set_xticks(x)
            else:
                for arm, y in series:
                    _, s = SYSTEM_STYLE[arm]
                    ax.plot(CONCS, y, color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                            markersize=12, markerfacecolor="white", markeredgewidth=2, linewidth=2.2,
                            zorder=3)
                ax.set_xscale("log", base=2)
                ax.set_xticks(CONCS)
                ax.minorticks_off()
            ax.set_xticklabels([str(c) for c in CONCS])
            vmax = np.nanmax(np.concatenate([y for _, y in series]))
            if np.isfinite(vmax) and vmax > 0:
                ax.set_ylim(0, vmax * (1 + YPAD_FRAC))

    if bar:
        handles = [mlines.Line2D([], [], color=SYSTEM_STYLE[arm][1]["color"], marker="s", linestyle="",
                                 markersize=25, label=SYSTEM_STYLE[arm][0])
                   for arm in ARMS if arm in present]
    else:
        handles = [line_handle(arm) for arm in ARMS if arm in present]
    if LEGEND_MODEL in MODELS:
        fig.legend(handles=handles, loc="lower center", ncol=(len(handles) + 1),
                   bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=FONT,
                   handlelength=2.5, columnspacing=1.0)
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.2)
    OUT_DIR.mkdir(exist_ok=True)
    for ext in (".pdf", ".png"):
        out = OUT_DIR / (Path(fname).stem + ext)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved {out}")
    plt.close(fig)


def main():
    global MODELS
    data = load_all()
    if PER_MODEL:
        everyone = MODELS
        for m in everyone:
            MODELS = [m]
            plot_all(data, "_" + MODEL_DISPLAY[m])
        MODELS = everyone
    else:
        plot_all(data, "")


def plot_all(data, suffix):
    plot_metric(data, "ttft", lambda ds: "TTFT (s)", f"eval_ttft{suffix}.pdf")
    plot_metric(data, "e2e", lambda ds: "E2E (s)", f"eval_e2e{suffix}.pdf")
    plot_metric(data, "quality", lambda ds: METRIC[ds], f"eval_quality{suffix}.pdf")
    plot_metric(data, "cached_share", lambda ds: "Cached share", f"eval_cached_share{suffix}.pdf", bar=True)
    plot_metric(data, "cached_total", lambda ds: "Cached tokens / req", f"eval_cached_tokens{suffix}.pdf", bar=True)
    plot_metric(data, "cached_raw", lambda ds: "Cached tokens", f"eval_cached_tokens_legacy{suffix}.pdf", bar=True)


if __name__ == "__main__":
    main()
