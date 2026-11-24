#!/usr/bin/env python3
"""Recompute every headline number of the InfixCache abstract from the result
files the experiment scripts write. CPU only; no engine is started.

Run in the sglang_orig env (benchmark_eval.py, which the plot loader imports,
needs `datasets` and `sglang`):

    python check_claims.py            # all claims
    python check_claims.py C3 C4      # some claims

Each claim prints the paper's value, the value recomputed here, and the files
it came from. A claim whose result files are missing prints MISSING and the
reproduce.sh subcommand that writes them.

Loaders are the ones the paper's figures use (no new scoring code):
  C3, C4   vldb_submission/evaluation/plot_eval_grid.py   (Figures 5-7)
  C1, C2   the PILOT_RESULT format summarised by
           vldb_submission/Ablation2_questionPosition/run_ablation.sh (Table 2)
  C5       vldb_submission/evaluation/repair_timing/summarize.py (Table S-repair)
  C6       sglang.bench_serving output, as in serving_after/plot_serving.py
  C7       vldb_submission/evaluation/chash_link/summary.md (Table 3)
"""
import glob
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

DS = Path(__file__).resolve().parents[1]          # DAG_SPLICE
VS = DS / "vldb_submission"
EV = VS / "evaluation"
ABL = VS / "Ablation2_questionPosition"


def pilot(path):
    d = None
    try:
        for line in open(path, errors="ignore"):
            if line.startswith("PILOT_RESULT"):
                d = json.loads(line[13:])
    except FileNotFoundError:
        pass
    return d


def rng(xs, k=2):
    xs = [x for x in xs if x is not None]
    return "-" if not xs else (f"{min(xs):.{k}f}" if len(xs) == 1 else f"{min(xs):.{k}f}-{max(xs):.{k}f}")


def head(cid, paper, source):
    print(f"\n=== {cid}  paper: {paper}\n    source: {source}")


# --------------------------------------------------------------- C1 / C2
ABL_MODELS = ["Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2.5-14B-Instruct",
              "Qwen2.5-32B-Instruct", "Qwen3-8B"]
ABL_ARMS = ["full", "norep", "best", "best_detect", "fixed_eq", "random", "score", "swap"]
ABL_LETTER = {"full": "full"}


def abl_cell(model, ds, arm, pick):
    """Mean over seeds of the wave-2 metric of the requests `pick` selects."""
    vals = []
    for s in range(3):
        f = glob.glob(f"{ABL}/{model}/{ds}/s{s}/{arm}/{ABL_LETTER.get(arm, 'best')}_gpu*.log")
        d = pilot(f[0]) if f else None
        if not d:
            continue
        w = [r for r in d["results"] if r["wave"] == 2 and pick(r)]
        if w:
            vals.append(st.mean(r["f1"] for r in w))
    return st.mean(vals) if vals else None, len(vals)


def c1_c2():
    head("C1", "question after: reuse ~ full prefill; question first: partial recompute cannot recover",
         "Ablation2_questionPosition/<model>/musique (run_ablation.sh), Table 2")
    head("C2", "position rule = full on question-first for 5 models; fixed/random/drift lose up to 0.23 F1",
         "same runs, question-first requests, MuSiQue")
    print(f"    {'model':28s} {'seeds':>5s} " + " ".join(f"{a:>11s}" for a in ABL_ARMS))
    worst = {"fixed_eq": 0, "random": 0, "score": 0}
    for m in ABL_MODELS:
        row, n = [], 0
        for a in ABL_ARMS:
            v, k = abl_cell(m, "musique", a, lambda r: r["question_first"])
            row.append(v); n = max(n, k)
        if n == 0:
            print(f"    {m:28s} MISSING  (reproduce.sh ablation)"); continue
        print(f"    {m:28s} {n:5d} " + " ".join("        -  " if v is None else f"{v:11.3f}" for v in row))
        full = row[0]
        for a in worst:
            v = row[ABL_ARMS.index(a)]
            if full is not None and v is not None:
                worst[a] = max(worst[a], full - v)
    print("    largest question-first loss vs full (F1): " +
          ", ".join(f"{a} {v:.3f}" for a, v in worst.items()))
    # question-after: no repair vs full (C1's first half)
    gaps = []
    for m in ABL_MODELS:
        f, _ = abl_cell(m, "musique", "full", lambda r: not r["question_first"])
        n, _ = abl_cell(m, "musique", "norep", lambda r: not r["question_first"])
        if f and n is not None:
            gaps.append(n / f)
    if gaps:
        print(f"    question-after, no repair / full F1, per model: {rng(gaps, 2)}")
    # 20 model-task pairs: overall metric, best vs each alternative, compared at
    # the 3 decimals the paper's tables print (an equal rounded value is a tie)
    wins = {a: 0 for a in ("fixed_eq", "score", "random", "swap")}
    ties = {a: 0 for a in wins}
    pairs = 0
    for m in ABL_MODELS:
        for ds in ("musique", "trec", "qmsum", "wmt16"):
            b, k = abl_cell(m, ds, "best", lambda r: True)
            if b is None:
                continue
            pairs += 1
            for a in wins:
                v, _ = abl_cell(m, ds, a, lambda r: True)
                if v is None:
                    continue
                if round(b, 3) > round(v, 3):
                    wins[a] += 1
                elif round(b, 3) == round(v, 3):
                    ties[a] += 1
    print(f"    overall metric, position beats alternative in N of {pairs} model-task pairs: {wins}, "
          f"ties {ties}   (paper: fixed 15, drift 16, random 16, reversed 18 of 20)")
    print("    note: the score field is named f1 for every task; it holds accuracy (trec), "
          "ROUGE-L (qmsum), chrF (wmt16)")


# --------------------------------------------------------------- C3 / C4
def grid():
    sys.argv = [sys.argv[0], str(EV / "after_stable")]
    sys.path.insert(0, str(EV))
    import plot_eval_grid as g  # sets ROOT from argv; reads <model>/<ds>/s*/c*/<arm>.log
    return g


def c3_c4():
    g = grid()
    data = g.load_all()
    if not data:
        head("C3/C4", "", "evaluation/after_stable"); print("    MISSING  (reproduce.sh eval)"); return
    head("C3", "4 tasks, 3 models: up to 5.1x more cached tokens/request than RadixAttention (MuSiQue 4.8-5.1x; QMSum 2.6-3.5x; "
         "WMT16 3.4-4.2x; TREC +19-25%)", "evaluation/after_stable (run_eval_after.sh), Figure 5")
    for ds in g.DATASETS:
        r_base, r_vllm, tok = [], [], []
        for m in g.MODELS:
            if (m, ds, "best") not in data:
                continue
            b = data[(m, ds, "best")]["cached_total"]
            for i, c in enumerate(g.CONCS):
                if (m, ds, "base") in data:
                    r_base.append(b[i] / data[(m, ds, "base")]["cached_total"][i])
                if (m, ds, "vllm_pc") in data:
                    r_vllm.append(b[i] / data[(m, ds, "vllm_pc")]["cached_total"][i])
                tok.append(b[i])
        print(f"    {ds:8s} InfixCache tokens/req {rng(tok, 0):>10s}   x Radix {rng(r_base):>10s}   "
              f"x vLLM-APC {rng(r_vllm):>10s}   (all models, all C)")
    head("C4", "C=8-64: TTFT 1.7-2.7x vs Radix, 1.6-2.6x vs vLLM-APC; "
         "E2E 1.2-1.8x and 1.1-1.8x (excl. saturated Qwen2.5-32B QMSum at C=64)", "evaluation/after_stable, Figures 6-7, Table S-speedup")
    for key in ("ttft", "e2e"):
        for base in ("base", "vllm_pc"):
            per, c64 = [], []
            for m in g.MODELS:
                for ds in ("musique", "qmsum", "wmt16"):
                    if (m, ds, "best") not in data or (m, ds, base) not in data:
                        continue
                    rs = [data[(m, ds, base)][key][i] / data[(m, ds, "best")][key][i] for i in range(len(g.CONCS))]
                    print(f"      {key:4s} {base:8s} {g.MODEL_DISPLAY[m]:12s} {ds:8s} "
                          + " ".join(f"C{c}={r:.2f}x" for c, r in zip(g.CONCS, rs)))
                    for c, r in zip(g.CONCS, rs):
                        if m == "Qwen2.5-32B-Instruct" and ds == "qmsum" and c == 64:
                            continue  # KV pool saturated; discussed separately in section 6.3
                        per.append(r)
                        if c == 64:
                            c64.append(r)
            print(f"    {key.upper()} speedup over {base}, MuSiQue/QMSum/WMT16, excl. Qwen2.5-32B QMSum C=64: "
                  f"C=8-64 {rng(per)}   (C=64 only: {rng(c64)})")
    missing = [p for p in glob.glob(f"{EV}/after_stable/*/*/s*/c*/*.log")
               if not p.endswith(".queue") and pilot(p) is None]
    if missing:
        print(f"    {len(missing)} cell log(s) without PILOT_RESULT, e.g. {missing[0]}")


# --------------------------------------------------------------- C5
def c5():
    head("C5", "repair mechanism 38-56 ms (EPIC LegoLink-2/-16, CacheBlend-15) vs ~3 ms (InfixCache)",
         "evaluation/repair_timing (run.sh, run2.sh, summarize.py)")
    h = EV / "repair_timing"
    if not (h / "llama3" / "best.log").exists():
        print("    MISSING  (reproduce.sh repair-cost)"); return
    out = subprocess.run([sys.executable, str(h / "summarize.py"), str(h)], capture_output=True, text=True).stdout
    hot, mech = [], []
    for line in out.splitlines():
        if "hot path total" in line:
            hot.append(float(line.split("|")[2].strip(" *")))
        if line.startswith(("| kvlinktok-2", "| kvlinktok-16", "| cacheblend-15")):
            mech.append(float(line.split("|")[8]))
    print(f"    InfixCache hot path ms/req (Llama-3-8B, Mistral-7B): {', '.join(f'{x:.2f}' for x in hot)}")
    print(f"    EPIC mechanism ms/req at its paper settings: {rng(mech)}")
    print("    F1 half of the claim ('full-recomputation-level F1 within run-to-run variation'): see C2 "
          "(position vs full, 3 seeds) and C8 (Figure 11, vs EPIC/CacheBlend)")


# --------------------------------------------------------------- C6
def c6():
    head("C6", "live serving at 16 req/s: mean TTFT 1.6-5.5x lower than RadixAttention (Llama-3-8B, Qwen3-8B)",
         "evaluation/serving_after (run_serving.sh), Figure 8, Table S-serving")
    h = EV / "serving_after"
    rows = []
    # Qwen2.5-32B: the paper body and plot_serving.py leave it out (its QMSum
    # InfixCache runs ran out of KV), but the abstract's lower bound 1.25x is its
    # MuSiQue cell, so it is shown here.
    for m in ("Meta-Llama-3-8B-Instruct", "Qwen3-8B", "Qwen2.5-32B-Instruct"):
        for ds in ("musique", "qmsum"):
            def ttft(arm):
                f = h / m / f"{arm}_{ds}_r16.jsonl"
                if not f.exists():
                    return None
                return json.loads(open(f).readline())["mean_ttft_ms"]
            b, e, v = ttft("best"), ttft("e"), ttft("vllm_pc")
            if b is None or e is None:
                print(f"    {m} {ds}: MISSING  (reproduce.sh serving)"); continue
            if m != "Qwen2.5-32B-Instruct":  # the paper's serving results: Llama-3-8B, Qwen3-8B
                rows.append(e / b)
            print(f"    {m:26s} {ds:8s} TTFT ms best {b:7.0f}  radix {e:7.0f} ({e / b:.2f}x)  "
                  f"vllm_pc {v if v is None else round(v)}" + ("" if v is None else f" ({v / b:.2f}x)"))
    if rows:
        print(f"    speedup over RadixAttention at 16 req/s, Llama-3-8B and Qwen3-8B: {rng(rows)}")


# --------------------------------------------------------------- C7
def c7():
    head("C7 (body, follow-up turn)", "second turn 6.4x faster TTFT than w/o linking on Llama-3-8B; "
         "2.6-6.9x vs content-hash index", "evaluation/chash_link/summary.md (Table 3)")
    f = EV / "chash_link" / "summary.md"
    if not f.exists():
        print("    MISSING  (reproduce.sh followup)"); return
    model = None
    for line in open(f):
        if line.startswith("## "):
            model = line[3:].split(",")[0]
        elif line.startswith("| ") and model and line.split("|")[1].strip() in (
                "InfixCache", "w/o path linking", "Content hash"):
            c = [x.strip() for x in line.split("|")]
            print(f"    {model:26s} {c[1]:18s} T2 TTFT {c[4].split()[0]} s")


# --------------------------------------------------------------- C8
def c8():
    head("C8 (body, Figure 11)", "scaled RoPE: InfixCache F1 0.451 vs full 0.458 (Llama-3.1-8B), 0.402 vs 0.424 "
         "(Qwen2.5-7B YaRN); position-independent baselines lose 0.18-0.23 F1",
         "benchmark/agentic/results/rope/e2e/q5_table.md (rope_check/run_q5_baselines.sh -> run_e2e.sh)")
    f = DS.parents[1] / "agentic" / "results" / "rope" / "e2e" / "q5_table.md"
    if not f.exists():
        print("    MISSING  (reproduce.sh rope)"); return
    for line in open(f):
        if line.startswith("| ") and not line.startswith("| Model"):
            print("    " + line.rstrip())


CLAIMS = {"C1": c1_c2, "C2": c1_c2, "C3": c3_c4, "C4": c3_c4, "C5": c5, "C6": c6, "C7": c7, "C8": c8}

if __name__ == "__main__":
    want = [a.upper() for a in sys.argv[1:]] or list(CLAIMS)
    done = set()
    for c in want:
        fn = CLAIMS[c]
        if fn not in done:
            fn(); done.add(fn)
