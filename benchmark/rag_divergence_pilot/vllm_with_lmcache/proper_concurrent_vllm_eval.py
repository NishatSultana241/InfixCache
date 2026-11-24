"""proper_concurrent_vllm_eval.py -- the vLLM counterpart of
DAG_SPLICE/proper_concurrent_eval.py (shared-paragraph workload, groups and
waves, question first / after / mixed).

concurrent_vllm_eval.py is NOT comparable to proper_concurrent_eval.py: it
pre-warms each question's own single document, has no paragraphs shared
between different requests, no waves, no question-first layout, and uses
Qwen2.5-14B with enforce_eager. This script instead replays the exact token-id
prompts that proper_concurrent_eval.py builds (dumped with PROPER_DUMP_PROMPTS,
so tokenization, paragraph order, preamble and chat wrapping are identical)
with the same scheduling:

- groups run back to back, CONCURRENCY // (GROUP - 1) at a time
  (PROPER_GROUP_CONCURRENCY); in each group the wave-1 request runs first,
  then the wave-2 members concurrently; at most CONCURRENCY in flight;
- one untimed "Warm up." request first, no pre-caching;
- greedy decoding, max_new_tokens from the dump; same F1 scoring
  (byte-identical to benchmark_eval.py);
- TTFT = submission (after the semaphore) to first streamed output,
  E2E = submission to last output.

Engine settings matched to the SGLang runs (Qwen2.5-32B-Instruct, one A100
80 GB): CUDA graphs on (enforce_eager=False), max_num_batched_tokens 8192 (=
SGLang's chunked_prefill_size on this GPU), KV pool capped to the SGLang pool
(VLLM_KV_TOKENS, default 40216 tokens; 0 = vLLM's own size).

Usage (lmcache_test env):
    # 1. dump the prompts (sglang env; no engine is started)
    PROPER_QUESTION_FIRST=mixed PROPER_GROUP=4 PROPER_DUMP_PROMPTS=p.json \
      SGLANG_EVAL_MODEL=Qwen/Qwen2.5-32B-Instruct \
      python proper_concurrent_eval.py e 128 musique 16
    # 2. replay on vLLM
    python proper_concurrent_vllm_eval.py <prefix_cache|baseline> p.json [concurrency]

Mode lmc_blend-<N> (2026-10-19): CacheBlend as shipped in LMCache 0.5.3
(in-process LMCacheConnectorV1, enable_blending, layerwise, check layer 1,
recompute ratio N%) on the same vLLM 0.25.1 (lmcache_test env; its
gpu_worker.py already registers the model with LMCache). CacheBlend reuses a
segment only between LMCache's separator (blend_special_str "# #"), so every
prompt is rebuilt from the dump's segments with the separator's tokens
(encoded exactly as LMCache does: tokenizer.encode("# #")[1:]) between
consecutive segments; nothing else changes. No offline precompute:
the wave-1 request of each group stores its segments' KV (computed in its own
context), wave 2 blends them -- the same donor scheme as SGLang arm best.
enforce_eager (layerwise blending needs it). lmc_blend-100 recomputes every
token: the cost of the separators alone, for quality. LMCache's lookup stops
at the first segment it does not hold, so a request's own unshared
paragraphs cut its reuse short (musique: 26% of the prompt). lmc_blendpre-<N>
is CacheBlend's own setting (as in its paper and EPIC): before timing, every
segment except each prompt's last (the question) is stored once on its own,
untimed, so every paragraph hits.

Output: PILOT_RESULT with the same fields as proper_concurrent_eval.py
(per-result wave / group / layout / question_first, wave1 / wave2 summaries),
plus per-request cached_tokens (vLLM prefix-cache hits).
"""
import asyncio, collections, json, os, re, statistics, string, subprocess, sys, threading, time

MODE = sys.argv[1]
assert MODE in ("prefix_cache", "baseline") or re.fullmatch(r"lmc_blend(pre)?-\d+", MODE), MODE
BLEND = MODE.startswith("lmc_blend")
BLEND_SEP = "# #"  # LMCache strips the configured string
if BLEND:  # read by LMCache when the engine builds its connector
    os.environ.update({
        "LMCACHE_CHUNK_SIZE": "256", "LMCACHE_ENABLE_BLENDING": "True",
        "LMCACHE_BLEND_SPECIAL_STR": BLEND_SEP, "LMCACHE_USE_LAYERWISE": "True",
        "LMCACHE_BLEND_CHECK_LAYERS": "1",
        "LMCACHE_BLEND_RECOMPUTE_RATIOS": str(int(MODE.split("-")[1]) / 100),
        "LMCACHE_LOCAL_CPU": "True", "LMCACHE_MAX_LOCAL_CPU_SIZE": os.environ.get("LMC_CPU_GB", "20")})
PROMPTS = json.load(open(sys.argv[2]))
CONCURRENCY = int(sys.argv[3]) if len(sys.argv) > 3 else 16
GROUP = PROMPTS["group"]
MODEL = os.environ.get("VLLM_EVAL_MODEL", PROMPTS["model"])
MAX_NEW_TOKENS = PROMPTS["max_new_tokens"]
BLOCK_SIZE = int(os.environ.get("VLLM_BLOCK_SIZE", "16"))
KV_TOKENS = int(os.environ.get("VLLM_KV_TOKENS", "40216"))

from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.config import KVTransferConfig
from vllm.v1.engine.async_llm import AsyncLLM
from transformers import AutoTokenizer


# --- scoring: byte-identical to DAG_SPLICE/benchmark_eval.py ----------------
def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


TRUNCATE_BUFFER_WORDS = 1
TRUNCATE_MIN_WORDS = 3


def truncate_for_scoring(pred, gold):
    pred = pred.split("\n", 1)[0]
    max_words = max(len(gold.split()) + TRUNCATE_BUFFER_WORDS, TRUNCATE_MIN_WORDS)
    return " ".join(pred.split()[:max_words])


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p)
    rec = num_same / len(g)
    return 2 * prec * rec / (prec + rec)


def _lcs_len(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    lcs = _lcs_len(p, g)
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(g)
    return 2 * prec * rec / (prec + rec)


def score_against_golds(pred_text, golds):
    best = {"f1": -1.0, "rouge_l": 0.0, "scored_pred": "", "gold": golds[0]}
    for gold in golds:
        sp = truncate_for_scoring(pred_text, gold)
        f = f1(sp, gold)
        if f > best["f1"]:
            best = {"f1": f, "rouge_l": rouge_l(sp, gold), "scored_pred": sp, "gold": gold}
    return best


# --- same helpers as concurrent_eval_NEW.py ---------------------------------
class GpuMemSampler:
    def __init__(self, interval=0.25):
        self.interval, self.peak_mib = interval, {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.strip().splitlines():
                idx, used = [x.strip() for x in line.split(",")]
                self.peak_mib[idx] = max(self.peak_mib.get(idx, 0), int(used))
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self):
        self._sample()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self._sample()
        return dict(self.peak_mib)


def pctl(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))]


def _summary(rs, wall_s):
    lat = [r["latency_s"] for r in rs]
    ttfts = [r["ttft_s"] for r in rs]
    prompt = sum(r["prompt_tokens"] for r in rs)
    return {
        "n": len(rs),
        "avg_f1": round(statistics.mean(r["f1"] for r in rs), 3),
        "wall_time_s": round(wall_s, 3),
        "throughput_req_s": round(len(rs) / wall_s, 3),
        "avg_latency_s": round(statistics.mean(lat), 3),
        "p95_latency_s": round(pctl(lat, 95), 3),
        "avg_ttft_s": round(statistics.mean(ttfts), 3),
        "p50_ttft_s": round(pctl(ttfts, 50), 3),
        "p95_ttft_s": round(pctl(ttfts, 95), 3),
        "avg_prompt_tokens": round(prompt / len(rs), 1),
        # share of prompt tokens served from vLLM's prefix cache
        "cached_pct": round(100 * sum(r["cached_tokens"] or 0 for r in rs) / prompt, 1),
    }


async def run_one(llm, sem, p):
    async with sem:
        rid = f"{MODE}-{p['qi']}"
        t0 = time.time()
        first, out = None, None
        async for chunk in llm.generate(TokensPrompt(prompt_token_ids=p.get("blend_ids", p["ids"])),
                                        SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0,
                                                       # equal output length (see proper_concurrent_eval.py)
                                                       ignore_eos=os.environ.get("EVAL_IGNORE_EOS") == "1"),
                                        request_id=rid):
            if first is None:
                first = time.time()
            out = chunk
        dt = time.time() - t0
        text = (out.outputs[0].text or "").strip()
        best = score_against_golds(text, p["golds"])
        return {
            "rid": rid, "q": p["q"], "gold": best["gold"], "golds": p["golds"],
            "pred": text, "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3), "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": len(p.get("blend_ids", p["ids"])), "cached_tokens": out.num_cached_tokens,
            "latency_s": round(dt, 3), "ttft_s": round(first - t0, 3),
            "wave": p["wave"], "group": p["group"], "n_paragraphs": p["n_paragraphs"],
            "question_first": p["layout"] == "first", "layout": p["layout"],
        }


async def amain():
    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts = PROMPTS["prompts"]
    # PROPER_FOLLOWUP dumps: a wave-3 turn is sent when its turn 1 (after_qi) finishes
    followups = {f["after_qi"]: f for f in PROMPTS.get("followups", [])}
    if BLEND:  # the separator between consecutive segments (see module docstring)
        # exactly how LMCache's SegmentTokenDatabase finds it
        sep = tok.encode(BLEND_SEP)[1:]
        for p in prompts + list(followups.values()):
            parts, i = [], 0
            for _, n in p["segments"]:
                parts.append(p["ids"][i:i + n]); i += n
            p["blend_ids"] = [t for k, part in enumerate(parts) for t in (sep if k else []) + part]
    print(f"[WORKLOAD] engine=vllm mode={MODE} dataset={PROMPTS['dataset']} "
          f"requests={len(prompts)} group={GROUP} question_first={PROMPTS['question_first']} "
          f"paragraphs={PROMPTS['paragraphs']} shared_paragraphs={PROMPTS['shared_paragraphs']}",
          flush=True)

    sampler = GpuMemSampler()
    sampler.start()
    kwargs = dict(model=MODEL, dtype="auto", block_size=BLOCK_SIZE,
                  enable_prefix_caching=(MODE == "prefix_cache"),
                  gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", "0.9")),
                  enforce_eager=BLEND,
                  # VLLM_TP: tensor parallel over the visible GPUs (Mixtral: 2)
                  tensor_parallel_size=int(os.environ.get("VLLM_TP", "1")),
                  max_num_batched_tokens=int(os.environ.get("VLLM_MAX_BATCHED_TOKENS", "8192")))
    if KV_TOKENS:
        kwargs["num_gpu_blocks_override"] = -(-KV_TOKENS // BLOCK_SIZE)
    if BLEND:
        kwargs["kv_transfer_config"] = KVTransferConfig(kv_connector="LMCacheConnectorV1",
                                                        kv_role="kv_both")
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
    pool_tokens = llm.vllm_config.cache_config.num_gpu_blocks
    pool_tokens = pool_tokens * BLOCK_SIZE if pool_tokens else None

    # kernel warmup on an unrelated prompt, so no workload text gets cached
    async for _ in llm.generate(TokensPrompt(prompt_token_ids=tok("Warm up.", add_special_tokens=False)["input_ids"]),
                                SamplingParams(max_tokens=4, temperature=0), request_id="warmup-0"):
        pass
    if MODE.startswith("lmc_blendpre"):  # untimed corpus precompute (module docstring)
        segs = {}
        for p in prompts:
            i = 0
            for k, (_, n) in enumerate(p["segments"]):
                if k < len(p["segments"]) - 1:
                    segs.setdefault(tuple(p["ids"][i:i + n]), None)
                i += n
        for j, seg in enumerate(segs):
            async for _ in llm.generate(TokensPrompt(prompt_token_ids=list(seg)),
                                        SamplingParams(max_tokens=1, temperature=0),
                                        request_id=f"pre-{j}"):
                pass
        print(f"[PRECOMPUTE] {len(segs)} segments stored", flush=True)

    sem = asyncio.Semaphore(CONCURRENCY)
    seq = PROMPTS.get("sequential", False)  # MT-RAG: a group's turns in order
    group_sem = asyncio.Semaphore(int(os.environ.get(
        "PROPER_GROUP_CONCURRENCY",
        CONCURRENCY if seq else max(1, CONCURRENCY // max(1, GROUP - 1)))))
    by_group = {}
    for p in prompts:
        by_group.setdefault(p["group"], []).append(p)

    async def run_group(members):
        async with group_sem:
            if seq:
                return [await run_one(llm, sem, p) for p in members]
            first = await run_one(llm, sem, members[0])

            async def turns(p):
                r1 = await run_one(llm, sem, p)
                f = followups.get(p["qi"])
                return [r1] + ([await run_one(llm, sem, f)] if f else [])
            rest = await asyncio.gather(*[turns(p) for p in members[1:]])
            return [first] + [r for rs in rest for r in rs]

    t0 = time.time()
    groups = await asyncio.gather(*[run_group(m) for m in by_group.values()])
    wall = time.time() - t0
    results = [r for rs in groups for r in rs]
    waves = {"wall_time_s": round(wall, 3), "throughput_req_s": round(len(results) / wall, 3)}
    for wave in ((1, 2, 3) if followups else (1, 2)):
        waves[f"wave{wave}"] = _summary([r for r in results if r["wave"] == wave], wall)
        print(f"[WAVE {wave}] " + json.dumps(waves[f"wave{wave}"]), flush=True)
    peak_mem = sampler.stop()
    llm.shutdown()

    results.sort(key=lambda r: int(r["rid"].split("-")[-1]))
    print("PILOT_RESULT " + json.dumps({
        "arm": f"vllm_{MODE}", "engine": "vllm+lmcache" if BLEND else "vllm", "n": len(results),
        "dataset": PROMPTS["dataset"], "concurrency": CONCURRENCY, "model": MODEL,
        "script": "proper_concurrent_vllm_eval",
        "workload": {k: PROMPTS[k] for k in ("group", "own_distractors", "question_first",
                                             "seed", "order", "paragraphs", "shared_paragraphs")},
        "block_size": BLOCK_SIZE, "max_total_num_tokens": pool_tokens,
        "max_num_batched_tokens": kwargs["max_num_batched_tokens"],
        "max_new_tokens": MAX_NEW_TOKENS,
        "avg_f1": round(statistics.mean(r["f1"] for r in results), 3),
        **waves,
        "peak_gpu_mem_mib": peak_mem,
        "results": results,
    }), flush=True)


if __name__ == "__main__":
    asyncio.run(amain())
