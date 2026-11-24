#!/usr/bin/env python3
"""
Plots and table for the live-serving rerun (run_serving.sh): mean TTFT and
mean ITL vs Poisson request rate, one panel per (model, dataset); and the
16 req/s numbers as LaTeX rows.

Outputs (this folder): serving_ttft.{pdf,png}, serving_itl.{pdf,png},
serving_table.tex. Qwen2.5-32B is left out (its InfixCache QMSum runs ran out
of KV memory; adaptive_repair.md section 34).

usage: python plot_serving.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MODELS = {"Meta-Llama-3-8B-Instruct": "Llama-3-8B", "Qwen3-8B": "Qwen3-8B"}
DATASETS = {"musique": "MuSiQue", "qmsum": "QMSum"}
RATES = [2, 4, 8, 16]
ARMS = {
    "best": ("InfixCache", dict(color="#1f6feb", marker="o", linestyle="-")),
    "e": ("SGLang Radix", dict(color="#e8590c", marker="s", linestyle="--")),
    "vllm_pc": ("vLLM + Prefix Cache", dict(color="#2f9e44", marker="^", linestyle="-.")),
}
FONT = 28


def load(model, arm, ds, rate):
    f = HERE / model / f"{arm}_{ds}_r{rate}.jsonl"
    if not f.exists() or f.stat().st_size == 0:
        return None
    return [json.loads(l) for l in open(f)][-1]


def plot(key, ylabel, fname, log):
    panels = [(m, ds) for m in MODELS for ds in DATASETS]
    fig, axes = plt.subplots(1, len(panels), figsize=(20, 4))
    for ax, (m, ds) in zip(axes, panels):
        for arm, (_, s) in ARMS.items():
            pts = [(r, load(m, arm, ds, r)) for r in RATES]
            pts = [(r, d[key]) for r, d in pts if d]
            if pts:
                ax.plot(*zip(*pts), color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                        markersize=11, markerfacecolor="white", markeredgewidth=2, linewidth=2.2)
        ax.set_title(f"{MODELS[m]}, {DATASETS[ds]}", fontsize=FONT, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(RATES)
        ax.set_xticklabels([str(r) for r in RATES])
        ax.minorticks_off()
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_xlabel("Request rate (req/s)", fontsize=FONT)
        ax.tick_params(labelsize=FONT - 2)
        ax.grid(True, color="#D9D9D9")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(ylabel, fontsize=FONT)
    handles = [mlines.Line2D([], [], color=s["color"], marker=s["marker"], linestyle=s["linestyle"],
                             markersize=11, markerfacecolor="white", markeredgewidth=2, linewidth=2.2,
                             label=name) for name, s in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               frameon=False, fontsize=FONT)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{fname}.{ext}", dpi=200, bbox_inches="tight")
        print(f"saved {fname}.{ext}")
    plt.close(fig)


def table():
    rows = []
    for m, mn in MODELS.items():
        for ds, dn in DATASETS.items():
            d = {a: load(m, a, ds, 16) for a in ARMS}
            t = {a: d[a]["mean_ttft_ms"] for a in ARMS}
            i = {a: d[a]["mean_itl_ms"] for a in ARMS}
            th = {a: d[a]["output_throughput"] for a in ARMS}
            bold = lambda v, vals, low=True: (f"\\textbf{{{v:.0f}}}" if v == (min if low else max)(vals.values())
                                              else f"{v:.0f}")
            rows.append(f"{mn} & {dn} & " + " & ".join(bold(t[a], t) for a in ARMS) + " & "
                        + " & ".join(bold(i[a], i) for a in ARMS) + " & "
                        + " & ".join(bold(th[a], th, low=False) for a in ARMS) + r" \\")
    (HERE / "serving_table.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    plot("mean_ttft_ms", "Mean TTFT (ms)", "serving_ttft", log=True)
    plot("mean_itl_ms", "Mean ITL (ms)", "serving_itl", log=False)
    table()
