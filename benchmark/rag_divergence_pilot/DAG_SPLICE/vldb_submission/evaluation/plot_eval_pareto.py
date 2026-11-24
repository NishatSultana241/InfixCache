#!/usr/bin/env python3
"""
Quality-vs-TTFT ("Pareto front") scatter plots for the multi-task evaluation
runs, styled after results/by_dataset/new_results/plot_pareto_quality_vs_ttft.py.

Reads the per-run logs through plot_eval_grid.load_all() (same wave-2,
mean-over-seeds numbers as summarize.py). One row per model, one column per
dataset (musique, qmsum, trec, wmt16); each panel has one marker per system:
x = TTFT, y = the task metric (musique F1, qmsum ROUGE-L, trec accuracy,
wmt16 chrF).

The eval runs hold only the 15% setting of EPIC / LMCache, so they are single
points here, not the CacheBlend-N sweep of the reference script.

By default x and y are averaged over every concurrency level the system has
a run for; --conc picks one level instead.

Run (sglang_orig env):
    python plot_eval_pareto.py
    python plot_eval_pareto.py --conc 16
    python plot_eval_pareto.py after_stable [--conc 16]   # question-after runs
"""

import argparse
import sys

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

ARGV = sys.argv[1:]  # plot_eval_grid overwrites sys.argv for benchmark_eval
import plot_eval_grid as g  # noqa: E402

# same per-model layout as plot_eval_grid: one row of datasets per figure,
# file suffix _<model>; only the first model's figure has the legend
#FONT = g.FONT
#FIGSIZE = g.FIGSIZE


FONT = 28
FIGSIZE = (25,3)
FIGSIZE_LLAMA = (25,4)  # taller for the legend and dataset titles
XLABEL_MODEL = "Qwen2.5-32B-Instruct"  # the only model with the x label


# arm -> (display name, marker, color, size)
SYSTEM_STYLE = {
    "best": ("InfixCache","*", "#e03131", 420),
    "base": ("SGLang Radix", "P", "#2f9e44", 220),
    "vllm_pc": ("vLLM + Prefix Cache", "o", "#1971c2", 200),
    "full": ("Full Recompute", "^", "#212529", 220),
    "epic_cacheblend-15": ("CacheBlend-15 (EPIC)", "s", "#f08c00", 180),
    "epic_kvlink-15": ("EPIC-15 (LegoLink)", "s", "#4dabf7", 180),
    "lmc_blendpre-15": ("CacheBlend-15 (LMCache)", "D", "#9c36b5", 180),
}


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(g.SPINE_COLOR)
    ax.spines["bottom"].set_color(g.SPINE_COLOR)
    ax.grid(True, color=g.GRID_COLOR, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=FONT, colors="#333333", pad=2)
    ax.locator_params(axis="y", nbins=g.YTICK_BINS)
    # few, short x ticks (no 0.25 steps) -- more collide at FONT
    ax.locator_params(axis="x", nbins=3, steps=[1, 2, 5, 10])
    ax.margins(0.15)


def point(series, conc):
    """(TTFT, quality) at one concurrency, or the mean over those present."""
    ttft = np.asarray(series["ttft"], dtype=float)
    qual = np.asarray(series["quality"], dtype=float)
    if conc is not None:
        i = g.CONCS.index(conc)
        return ttft[i], qual[i]
    return np.nanmean(ttft), np.nanmean(qual)


def plot(data, conc, model, legend):
    """One row of datasets for one model; legend and dataset titles only when
    legend=True (the first model)."""
    figsize = FIGSIZE_LLAMA if model == "Meta-Llama-3-8B-Instruct" else FIGSIZE
    fig, axes = plt.subplots(1, len(g.DATASETS), figsize=figsize, squeeze=False)
    present = set()
    for row in range(1):
        for col, ds in enumerate(g.DATASETS):
            ax = axes[row][col]
            style_axes(ax)
            ys = []
            for arm, (_, marker, color, size) in SYSTEM_STYLE.items():
                if (model, ds, arm) not in data:
                    continue
                x, y = point(data[(model, ds, arm)], conc)
                if np.isnan(x) or np.isnan(y):
                    continue
                ax.scatter(x, y, marker=marker, color=color, s=size,
                           edgecolors="white", linewidths=1.2, zorder=4)
                ys.append(y)
                present.add(arm)
            if not ys:
                ax.axis("off")
                continue
            ax.set_xlim(left=0)
            lo, hi = min(ys), max(ys)
            ax.set_ylim(max(0, lo - 0.15 * (hi - lo + 0.05)), hi + 0.15 * (hi - lo + 0.05))
            if legend:
                ax.set_title(f"{g.DATASET_DISPLAY[ds]}\n{g.METRIC[ds]}", fontsize=FONT,
                             fontweight="bold", pad=8)
        axes[row][0].set_ylabel("Score", fontsize=FONT)
        # anchored to the y label so it sits just left of it at any font size
        axes[row][0].annotate(
            g.MODEL_DISPLAY[model], xy=(0, 0.5), xycoords=axes[row][0].yaxis.label,
            xytext=(-12, 0), textcoords="offset points",
            rotation=90, va="center", ha="right", fontsize=FONT, fontweight="bold",
        )
    if model == XLABEL_MODEL:
        for col in range(len(g.DATASETS)):
            axes[-1][col].set_xlabel("TTFT (s)", fontsize=FONT)

    if legend:
        handles = [
            mlines.Line2D([], [], color=color, marker=marker, linestyle="",
                          markersize=18 if marker == "*" else 13, label=name)
            for arm, (name, marker, color, _) in SYSTEM_STYLE.items() if arm in present
        ]
        # 3 columns keep the legend within FIGSIZE's width at FONT
        fig.legend(handles=handles, loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=35,
                   handlelength=0.8, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.2)

    g.OUT_DIR.mkdir(exist_ok=True)
    stem = ("eval_pareto" + (f"_c{conc}" if conc is not None else "")
            + "_" + g.MODEL_DISPLAY[model])
    for ext in (".pdf", ".png"):
        out = g.OUT_DIR / (stem + ext)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved {out.relative_to(g.HERE)}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?",
                        help="results folder, e.g. after_stable (plot_eval_grid reads it as ROOT; "
                             "default: the mixed runs in this folder)")
    parser.add_argument("--conc", type=int, choices=g.CONCS, default=None,
                        help="one concurrency level (default: mean over all levels)")
    args = parser.parse_args(ARGV)
    # load every system drawn here, not only those plot_eval_grid draws
    g.ARMS = list(SYSTEM_STYLE)
    data = g.load_all()
    for i, model in enumerate(g.MODELS):
        plot(data, args.conc, model, legend=(i == 0))


if __name__ == "__main__":
    main()
