"""Q5 (scaled RoPE): F1 vs TTFT, one panel per model, every system.

Reads <root>/<TAG>/musique/s0/c16/<arm>.log (PILOT_RESULT) written by
rope_check/run_q5_baselines.sh: SGLang a / e / best and the baselines vllm_pc,
lmc_blendpre-15, epic_kvlink-15 (Llama only). F1 and TTFT are wave-2 means
(the requests that reuse another request's spans), as analyze_e2e.py reports.
Missing arms are skipped. Also prints the table.

    python plot_q5_all.py [--root DIR] [--out q5_scaled_rope_all.pdf]
"""
import argparse
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=HERE)
ap.add_argument("--suffix", default="-jrs2")
ap.add_argument("--out", default=os.path.join(HERE, "q5_scaled_rope_all.pdf"))
A = ap.parse_args()

MODELS = [("Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("Qwen2.5-7B-Instruct-yarn4", "Qwen2.5-7B YaRN ×4")]
# arm -> (label, color, marker)
SYSTEMS = {
    # same markers/colors as the task-aware and Q6 figures
    "a": ("Full recompute", "#212529", "^"),
    "e": ("SGLang Radix", "#2ca02c", "P"),
    "vllm_pc": ("vLLM APC", "#1f6feb", "o"),
    "lmc_blendpre-15": ("CacheBlend 15%", "#9c36b5", "D"),
    "epic_kvlink-15": ("EPIC LegoLink 15%", "#5aa9f0", "s"),
    "best": ("InfixCache", "#d62728", "*"),
}


def load(tag, arm):
    f = os.path.join(A.root, tag + A.suffix, "musique", "s0", "c16", f"{arm}.log")
    if not os.path.exists(f):
        return None
    res = None
    for line in open(f):
        if line.startswith("PILOT_RESULT "):
            res = json.loads(line[len("PILOT_RESULT "):])
    if res is None:
        return None
    w = [r for r in res["results"] if str(r.get("wave")) == "2"]
    return (st.mean(r["f1"] for r in w), st.mean(r["ttft_s"] for r in w), len(w)) if w else None


data = {(m, a): load(m, a) for m, _ in MODELS for a in SYSTEMS}
print("| Model | System | F1 (wave 2) | TTFT mean (wave 2) | n |")
print("|---|---|---|---|---|")
for m, ml in MODELS:
    for a, (name, *_) in SYSTEMS.items():
        d = data[(m, a)]
        if d:
            print(f"| {ml} | {name} | {d[0]:.3f} | {d[1]:.3f} s | {d[2]} |")

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True)
for ax, (m, ml) in zip(axes, MODELS):
    for a, (name, color, marker) in SYSTEMS.items():
        d = data[(m, a)]
        if d is None:
            continue
        ax.scatter(d[1], d[0], s=90 if a == "best" else 35, marker=marker, linewidth=0.5,
                   zorder=4 if a == "best" else 3, label=name, facecolor=color, edgecolor=color)
    if not m.startswith("Llama"):
        ax.text(0.97, 0.04, "EPIC: Llama only", transform=ax.transAxes, ha="right",
                fontsize=6, color="#6b6b66")
    ax.set_title(ml, fontsize=8)
    ax.set_xlabel("TTFT (s)", fontsize=8)
    ax.margins(x=0.2, y=0.2)
    ax.grid(color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.tick_params(labelsize=7, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("F1", fontsize=8)
seen = {}
for ax in axes:  # legend over both panels (EPIC only appears in one)
    for h, l in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(l, h)
order = [SYSTEMS[a][0] for a in SYSTEMS if SYSTEMS[a][0] in seen]
fig.legend([seen[l] for l in order], order, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
           bbox_to_anchor=(0.5, 1.12), handletextpad=0.3, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
fig.savefig(A.out, bbox_inches="tight")
if A.out.endswith(".pdf"):
    fig.savefig(A.out[:-4] + ".png", dpi=300, bbox_inches="tight")
print("wrote", A.out)
