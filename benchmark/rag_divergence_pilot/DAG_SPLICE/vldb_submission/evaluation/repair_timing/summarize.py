"""Table for run.sh: per-request repair-mechanism cost, all 128 requests.

InfixCache: last [SPLICE-TIMING] totals / requests (CPU wall time; splice.fold
GPU synced). EPIC: mean of each request's timing_ms. "Fused excess" = EPIC's
fused prefill minus its own full prefill scaled to the tokens it forwarded,
i.e. what the fused forward costs beyond plain compute (old-KV RoPE
re-rotation, gathers, CacheBlend's full-length check layers).
"""
import glob
import json
import re
import statistics as st
import sys

H = sys.argv[1]


def pilot(path):
    d = None
    for line in open(path, errors="ignore"):
        if line.startswith("PILOT_RESULT"):
            d = json.loads(line[13:])
    return d


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, p=2):
    return "-" if x is None else f"{x:.{p}f}"


print("Repair-mechanism cost per request, MuSiQue, mixed layout, shuffled order, N=128 C=16, GPU 1.\n")
for mtag, name in (("llama3", "Llama-3-8B-Instruct"), ("mistral", "Mistral-7B-Instruct-v0.3")):
    print(f"## {name}\n")
    f = f"{H}/{mtag}/best.log"
    best = pilot(f) if glob.glob(f) else None
    if best:
        last = None
        for line in open(f, errors="ignore"):
            if line.startswith("[SPLICE-TIMING]"):
                last = line
        t = {k: float(v) for k, v in re.findall(r"(\S+)=([\d.]+)/\d+", last or "")}
        k = 1000 / best["n"]
        secs = sorted(n for n in t if n.startswith(("splice.", "cache.")))
        hot = sum(t[n] for n in secs) * k
        print(f"InfixCache arm best: recompute {best['wave2'].get('real_recompute_pct')}% of reused tokens, "
              f"TTFT {best['wave2']['avg_ttft_s']:.3f} s (wave 2)\n")
        print("| Section | ms/req |\n|---|---|")
        for n in secs:
            print(f"| {n} | {t[n] * k:.3f} |")
        print(f"| **hot path total** | **{hot:.3f}** |\n")
    else:
        print("InfixCache arm best: missing\n")

    normal = pilot(f"{H}/{mtag}/epic_normal.log") if glob.glob(f"{H}/{mtag}/epic_normal.log") else None
    per_tok = None
    if normal:
        rs = [r for r in normal["results"] if "prefill_ms" in r.get("timing_ms", {})]
        per_tok = sum(r["timing_ms"]["prefill_ms"] for r in rs) / sum(r["prompt_tokens"] for r in rs)
        print(f"EPIC full prefill: {mean(r['timing_ms']['prefill_ms'] for r in rs):.2f} ms/req, "
              f"{per_tok * 1000:.1f} us/token\n")
    print("| EPIC arm | fwd tokens/req | plan ms | install ms (H2D+gather) | select ms | fused prefill ms "
          "| fused excess ms | mechanism total ms | TTFT s (wave 2) |")
    print("|---|---|---|---|---|---|---|---|---|")
    # kvlink-15 = first 15% of each paragraph; kvlinktok-k = EPIC paper's LegoLink-k (first k tokens)
    for arm in ("kvlinktok-2", "kvlinktok-16", "kvlink-15", "cacheblend-15"):
        p = f"{H}/{mtag}/epic_{arm}.log"
        d = pilot(p) if glob.glob(p) else None
        if not d:
            print(f"| {arm} | missing |")
            continue
        rs = d["results"]
        tm = lambda key: mean(r.get("timing_ms", {}).get(key) for r in rs)
        fwd = mean(r["applied_imp_tokens"] for r in rs)  # fresh text + repaired paragraph tokens
        excess = (mean(r["timing_ms"]["prefill_ms"] - per_tok * r["applied_imp_tokens"] for r in rs
                       if per_tok and r["applied_imp_tokens"] is not None and "prefill_ms" in r.get("timing_ms", {}))
                  if per_tok else None)
        total = sum(x for x in (tm("plan_ms"), tm("install_ms"), excess) if x is not None)
        print(f"| {arm} | {fmt(fwd, 0)} | {fmt(tm('plan_ms'), 3)} | {fmt(tm('install_ms'))} | {fmt(tm('select_ms'))} "
              f"| {fmt(tm('prefill_ms'))} | {fmt(excess)} | {total:.2f} | {d['wave2']['avg_ttft_s']:.3f} |")
    print()
