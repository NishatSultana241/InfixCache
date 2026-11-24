"""Content hash + linking vs the paper's two-turn arms, per model, mean over
seeds (min-max), as ../overhead_seeds/run.sh summarizes: turn 1 = wave 2,
turn 2 = wave 3, peak cached tokens from [CACHE-SIZE] lines.
References: Llama-3-8B ../overhead_seeds/s{0,4,7}, others ../q6_models/<model>/s{0,1,2}.
Usage: python summarize.py > summary.md"""
import glob
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.dirname(HERE)
MODELS = [
    ("Meta-Llama-3-8B-Instruct", (0, 4, 7), lambda a, s: f"{EV}/overhead_seeds/s{s}/{a}",
     [("best", "InfixCache"), ("best_old", "w/o path linking"), ("best_chash", "Content hash"), ("base", "Radix tree")]),
    ("Qwen2.5-14B-Instruct", (0, 1, 2), lambda a, s: f"{EV}/q6_models/Qwen2.5-14B-Instruct/s{s}/{a}",
     [("best", "InfixCache"), ("best_nolink", "w/o path linking"), ("best_chash", "Content hash"), ("base", "Radix tree")]),
    ("Mistral-7B-Instruct-v0.3", (0, 1, 2), lambda a, s: f"{EV}/q6_models/Mistral-7B-Instruct-v0.3/s{s}/{a}",
     [("best", "InfixCache"), ("best_nolink", "w/o path linking"), ("best_chash", "Content hash"), ("base", "Radix tree")]),
]


def one(d):
    fs = glob.glob(f"{d}/*.log")
    if not fs:
        return None
    res, c = None, 0
    for l in open(fs[0], errors="ignore"):
        m = re.search(r"\[CACHE-SIZE\] cached=(-?\d+)", l)
        if m:
            c = max(c, int(m[1]))
        if l.startswith("PILOT_RESULT"):
            res = json.loads(l[13:])
    if not res or "wave3" not in res:
        return None
    return (res["wave2"]["avg_ttft_s"], res["wave3"]["avg_ttft_s"], res["wave2"]["avg_latency_s"],
            res["wave3"]["avg_latency_s"], res["wave2"]["avg_f1"], res["wave3"]["avg_f1"], c)


for tag, seeds, ref, arms in MODELS:
    print(f"\n## {tag}, two-turn LongBench 2wikimqa, N=132 C=16, seeds {'/'.join(map(str, seeds))}\n")
    print("| Arm | seeds | T1 TTFT s | T2 TTFT s | T1 E2E s | T2 E2E s | T1 F1 | T2 F1 | peak cached |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows_by = [(name, [one(ref(a, s)) for s in seeds]) for a, name in arms]
    rows_by.insert(3, ("Content hash + linking", [one(f"{HERE}/{tag}/s{s}/chash_link") for s in seeds]))
    rows_by.insert(4, ("Content hash + own copy", [one(f"{HERE}/{tag}/s{s}/chash_own") for s in seeds]))
    for name, rows in rows_by:
        rows = [r for r in rows if r]
        if not rows:
            print(f"| {name} | 0 | missing |")
            continue
        f = lambda i, p=2: (f"{st.mean(r[i] for r in rows):.{p}f} "
                            f"[{min(r[i] for r in rows):.{p}f}-{max(r[i] for r in rows):.{p}f}]")
        print(f"| {name} | {len(rows)} | {f(0)} | {f(1)} | {f(2)} | {f(3)} | {f(4, 3)} | {f(5, 3)} | "
              f"{st.mean(r[6] for r in rows) / 1000:.0f}k |")
