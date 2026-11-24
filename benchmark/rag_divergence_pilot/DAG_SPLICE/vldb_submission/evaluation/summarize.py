"""Tables for run_eval.sh: per (model, dataset, C), mean (min-max) over seeds
of cached-token share, TTFT, E2E and the task metric, wave 2.

- Task metric, recomputed here from each answer so every system is scored
  the same way (the vLLM / EPIC / LMCache replayers only know QA F1):
  musique F1 (benchmark_eval.score_against_golds), trec exact label, qmsum
  ROUGE-L, wmt16 chrF -- the scorers of proper_concurrent_eval.task_score.
- Cached share = cached prompt tokens / prompt tokens: SGLang base and vLLM
  report prefix-cache hits; SGLang best adds the infix spans it reused (kept
  span tokens from its splice dump, benchmark_eval.compute_kept_span_tokens_by_rid).
  EPIC and LMCache CacheBlend reuse every paragraph by construction: "-".

Usage: python summarize.py <evaluation dir>  (sglang_orig env)
"""
import collections, glob, json, os, statistics as st, sys

H = sys.argv[1]
sys.argv = [sys.argv[0], "best", "8", "musique"]  # benchmark_eval parses argv on import
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # DAG_SPLICE
import benchmark_eval as be  # noqa: E402

METRIC = {"musique": "F1", "trec": "accuracy", "qmsum": "ROUGE-L", "wmt16": "chrF"}
ARMS = [("full", "SGLang full recompute"), ("best", "SGLang arm best"), ("base", "SGLang trie (arm E)"),
        ("vllm_pc", "vLLM APC"), ("epic_normal", "EPIC full prefill"), ("epic_cacheblend-15", "EPIC CacheBlend 15%"),
        ("epic_kvlink-15", "EPIC LegoLink 15%"), ("lmc_blendpre-15", "LMCache CacheBlend 15%")]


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
    out = {"metric": [], "first": [], "after": [], "cached": [], "ttft": [], "e2e": []}
    for sd in sorted(glob.glob(f"{H}/{model}/{ds}/s*")):
        d = load(f"{sd}/c{c}/{arm}.log")
        if d is None:
            continue
        w = [r for r in d["results"] if r["wave"] == 2]
        sc = {r["rid"]: score(ds, r["pred"], r["golds"]) for r in w}
        out["metric"].append(st.mean(sc.values()))
        out["first"].append(st.mean(sc[r["rid"]] for r in w if r["question_first"]))
        out["after"].append(st.mean(sc[r["rid"]] for r in w if not r["question_first"]))
        out["ttft"].append(st.mean(r["ttft_s"] for r in w))
        out["e2e"].append(st.mean(r["latency_s"] for r in w))
        if arm in ("best", "base", "full", "vllm_pc"):
            kept = {}
            if arm == "best":
                dumps = glob.glob(f"{sd}/c{c}/sglang_best/best_gpu*.jsonl")
                if dumps:
                    kept = be.compute_kept_span_tokens_by_rid(dumps[0], {r["rid"] for r in w})
            out["cached"].append(st.mean(min(r["prompt_tokens"], (r.get("cached_tokens") or 0)
                                             + kept.get(r["rid"], 0)) / r["prompt_tokens"] for r in w))
    return out


def fmt(v, k=3):
    if not v:
        return "-"
    return f"{st.mean(v):.{k}f}" + (f" ({min(v):.{k}f}-{max(v):.{k}f})" if len(v) > 1 else "")


print("# Evaluation: cached tokens, TTFT, E2E, task metric\n")
print("Mixed layout (half own-text-first, half after), shuffled, N=128, wave 2 (96 requests), "
      "mean (min-max) over seeds. Cached = share of prompt tokens served from cache (SGLang best: "
      "prefix hits + reused infix spans). Script: run_eval.sh.\n")
for model in sorted(m for m in os.listdir(H) if os.path.isdir(f"{H}/{m}") and m != "prompts"):
    for ds in METRIC:
        concs = sorted({int(p.rsplit("c", 1)[1]) for p in glob.glob(f"{H}/{model}/{ds}/s*/c*")})
        if not concs:
            continue
        print(f"## {model}, {ds} ({METRIC[ds]})\n")
        print("| C | Arm | seeds | cached | TTFT s | E2E s | metric | first | after |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c in concs:
            for arm, name in ARMS:
                x = cell(model, ds, c, arm)
                if not x["metric"]:
                    continue
                print(f"| {c} | {name} | {len(x['metric'])} | {fmt(x['cached'])} | {fmt(x['ttft'], 2)} | "
                      f"{fmt(x['e2e'], 2)} | {fmt(x['metric'])} | {fmt(x['first'])} | {fmt(x['after'])} |")
        print()
