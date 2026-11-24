"""concurrent_eval_NEW.py -- exercises the REAL donor-ancestor path that
concurrent_eval.py structurally cannot.

Background (see dag_splice.py's _score_and_trim docstring and
divergence.py's module docstring): the divergence score is
d = w_struct*d_struct + (1-w_struct)*d_repr, where d_struct is meant to
measure how much a donor's real preceding context (its ancestor chain in
the tree) differs from the recipient's own preceding context. In
concurrent_eval.py, every document is pre-ingested via a STANDALONE
max_new_tokens=0 prefill (RagCorpus Phase 1) with nothing before it, so its
tree node's parent is always root -- tree.ancestor_tokens() (now wired in,
see tree_v2.cpp) correctly returns [] for it, d_struct is frozen at 1.0,
and benchmark_eval.py sets SGLANG_SPLICE_WSTRUCT=0.0 specifically because of
this. No benchmark script change could have fixed that -- it needed the
ancestor_tokens binding itself (now added).

This script gives d_struct something real to measure instead:
- NO pre-ingestion phase. Every request (first AND repeat occurrence of a
  document) is submitted as one genuine, live, in-flight request in the
  SAME timed batch -- exactly the "concurrent requests" scenario the
  original (pre-RAG-pivot) design targeted.
- Each request's PRECEDING content (the few-shot preamble before the
  document) is rotated across 4 real variants (0/2/3/5-shot) keyed by
  qi % 4, instead of one universal shared sys_text. Two requests that
  happen to reference the SAME underlying document (qasper/multinews
  naturally have several questions per document, see load_examples_*) will
  usually have DIFFERENT preceding variants, so the second one's tree walk
  cannot just extend the first one's trie path -- it MISSES at the
  document boundary and must take a real DAG hop into the first request's
  document node, whose ancestor chain is that first request's own
  few-shot variant, not root. That is a real, non-constant donor prefix,
  and tree.ancestor_tokens() now returns it instead of [].
- SGLANG_SPLICE_WSTRUCT defaults to 0.5 here (divergence.py's own module
  default), not 0.0 -- there's finally something for it to weight. Override
  with SGLANG_SPLICE_WSTRUCT_NEW (not SGLANG_SPLICE_WSTRUCT directly:
  benchmark_eval.py's own arm-D setdefault runs first on import and would
  otherwise win the ambiguity between "caller set it" and "arm D defaulted
  it").

Usage (identical CLI to concurrent_eval.py):
    python3 concurrent_eval_NEW.py <arm a-f> <n> <dataset> [concurrency]

Output: same PILOT_RESULT line as concurrent_eval.py, plus one extra
ANCESTOR_DIAG line reporting what fraction of splices actually got a
non-empty, non-trivial donor ancestor (the thing this script exists to
produce) -- read that first; if it's ~0, the workload didn't do its job
and the PILOT_RESULT numbers below aren't testing what this script claims.
"""
import asyncio, json, os, statistics, subprocess, sys, threading, time



# Importing benchmark_eval executes its top-level code: it reads
# sys.argv[1..3] (same positions we use), sets all the arm env vars, and
# defines MODEL, loaders, and scoring functions. Extra argv[4] is ours only.
import benchmark_eval as base

# Override arm D's SGLANG_SPLICE_WSTRUCT=0.0 (benchmark_eval.py sets this
# because RAG-document splices have no real ancestor there -- see module
# docstring above). This script's workload gives d_struct real signal, so
# restore divergence.py's own module default (0.5) unless the caller
# explicitly asks for something else via SGLANG_SPLICE_WSTRUCT_NEW. Must
# happen before Engine construction (divergence.py reads the env var at
# import time into a module-level constant).
os.environ["SGLANG_SPLICE_WSTRUCT"] = os.environ.get("SGLANG_SPLICE_WSTRUCT_NEW", "0.5")

from sglang.srt.entrypoints.engine import Engine
from transformers import AutoTokenizer

ARM = base.ARM
N = base.N
DATASET = base.DATASET
CONCURRENCY = int(sys.argv[4]) if len(sys.argv) > 4 else N


# ---------------------------------------------------------------------------
# Peak-GPU-memory sampler (nvidia-smi polling; ~0.25s resolution). Identical
# to concurrent_eval.py's.
# ---------------------------------------------------------------------------
class GpuMemSampler:
    def __init__(self, interval=0.25):
        self.interval = interval
        self.peak_mib = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout
            for line in out.strip().splitlines():
                idx, used = [x.strip() for x in line.split(",")]
                used = int(used)
                if used > self.peak_mib.get(idx, 0):
                    self.peak_mib[idx] = used
        except Exception:
            pass  # sampling must never take down the eval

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
    k = max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))
    return s[k]


async def run_one(engine, sem, qi, q, golds, prompt_ids):
    """One request: submit under the semaphore, stream, record TTFT/latency.
    Identical to concurrent_eval.py's -- the difference in this script is
    entirely in how prompt_ids gets built (amain below), not in submission.
    """
    async with sem:
        rid = f"{ARM}-{qi}"
        t0 = time.time()
        first_chunk_time = None
        out = None
        gen = await engine.async_generate(
            input_ids=prompt_ids,
            sampling_params={"max_new_tokens": base.MAX_NEW_TOKENS,
                             "temperature": 0},
            stream=True, rid=rid)
        async for chunk in gen:
            if first_chunk_time is None:
                first_chunk_time = time.time()
            out = chunk
        dt = time.time() - t0
        ttft = first_chunk_time - t0
        text = (out.get("text", "") or "").strip()
        mi = out.get("meta_info", {})
        best = base.score_against_golds(text, golds)
        return {
            "rid": rid, "q": q, "gold": best["gold"], "golds": golds,
            "pred": text.strip(), "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3),
            "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": mi.get("prompt_tokens"),
            "cached_tokens": mi.get("cached_tokens"),
            "latency_s": round(dt, 3),
            "ttft_s": round(ttft, 3),
        }


def _ancestor_diagnostic(dump_path, rids):
    """Read the splice dump BEFORE base.cleanup_splice_dump() deletes it and
    report how many splice records actually got a real (non-empty) donor
    ancestor -- lca_len>0 means tree.ancestor_tokens() returned something
    and it shared a real common prefix with the recipient's own context;
    d_struct<1.0 is the direct consequence. If n_real_ancestor is ~0 here,
    this workload isn't producing the DAG-hop-onto-a-live-donor scenario it
    was designed for (e.g. too few repeat-document questions at this n),
    and the PILOT_RESULT below is not testing what this script claims to.
    """
    n_total = n_real_ancestor = n_unscored = 0
    d_structs = []
    if not dump_path or not os.path.exists(dump_path):
        return {"n_total": 0, "n_real_ancestor": 0, "mean_d_struct": None, "n_unscored": 0}
    with open(dump_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("rid") not in rids:
                continue
            # spliced-but-never-scored spans (unscored_chain /
            # unscored_min_reuse) carry null score fields -- no ancestor
            # lookup happened for them, so they say nothing here
            if rec.get("d_struct") is None:
                n_unscored += 1
                continue
            n_total += 1
            d_structs.append(rec.get("d_struct", 1.0))
            if rec.get("lca_len", 0) > 0:
                n_real_ancestor += 1
    return {
        "n_total": n_total,
        "n_real_ancestor": n_real_ancestor,
        "mean_d_struct": round(statistics.mean(d_structs), 4) if d_structs else None,
        "n_unscored": n_unscored,
    }


async def amain():
    tok = AutoTokenizer.from_pretrained(base.MODEL, trust_remote_code=True)
    examples = base.load_examples(N)

    sampler = GpuMemSampler()
    sampler.start()

    _cap = os.environ.get("SGLANG_EVAL_MAX_TOTAL_TOKENS")
    _quant = os.environ.get("SGLANG_EVAL_QUANTIZATION")
    engine = Engine(model_path=base.MODEL, disable_cuda_graph=False,
                    disable_piecewise_cuda_graph=False,
                    mem_fraction_static=float(os.environ.get("SGLANG_EVAL_MEM_FRACTION", "0.9")),
                    max_total_tokens=int(_cap) if _cap else None,
                    quantization=_quant,
                    trust_remote_code=True,
                    log_level=os.environ.get("SGLANG_EVAL_LOG_LEVEL", "warning"))
    n_layers = engine.tokenizer_manager.model_config.hf_config.num_hidden_layers
    try:
        pool_tokens = engine._scheduler_init_result.scheduler_infos[0]["max_total_num_tokens"]
    except Exception as e:
        print(f"[POOL] could not read pool size: {e!r}", flush=True)
        pool_tokens = None
    print(f"[POOL] max_total_num_tokens={pool_tokens}", flush=True)

    # ---- 4 real preceding-context variants (verbatim from concurrent_eval.py) --
    # Rotated by qi % 4 below instead of one universal sys_text -- this is
    # the whole mechanism: two requests sharing the same document but
    # different qi usually get DIFFERENT preceding content, forcing a real
    # DAG hop (not a trie extension) onto a donor with a real ancestor.
    sys_variants = [
        "Answer using the context.\n\nContext:\n",
        (
            "Answer using the context provided.\n\n"
            "Example 1:\n"
            "Context: The paper introduces Transformer-XL for long sequences.\n"
            "Question: What model is introduced?\n"
            "Answer: Transformer-XL\n\n"
            "Example 2:\n"
            "Context: MNMT models were compared against baseline phrase-based MT.\n"
            "Question: which multilingual approaches do they compare with?\n"
            "Answer: multilingual NMT (MNMT)\n\n"
            "Context:\n"
        ),
        (
            "Answer using the context provided.\n\n"
            "Example 1:\n"
            "Context: The paper introduces Transformer-XL, an architecture that enables learning dependency beyond a fixed length without disrupting temporal coherence.\n"
            "Question: What architecture is introduced?\n"
            "Answer: Transformer-XL\n\n"
            "Example 2:\n"
            "Context: The authors present experiments on the QASPER dataset, comparing their method against multilingual NMT (MNMT) baselines.\n"
            "Question: which multilingual approaches do they compare with?\n"
            "Answer: multilingual NMT (MNMT)\n\n"
            "Example 3:\n"
            "Context: We train our models using AdamW optimizer with a learning rate of 3e-4 and a batch size of 32 on 8 A100 GPUs.\n"
            "Question: What optimizer was used for training?\n"
            "Answer: AdamW\n\n"
            "Context:\n"
        ),
        (
            "Answer using the context provided.\n\n"
            "Example 1:\n"
            "Context: The paper introduces Transformer-XL, an architecture that enables learning dependency beyond a fixed length without disrupting temporal coherence.\n"
            "Question: What architecture is introduced?\n"
            "Answer: Transformer-XL\n\n"
            "Example 2:\n"
            "Context: The authors present experiments on the QASPER dataset, comparing their method against multilingual NMT (MNMT) baselines.\n"
            "Question: which multilingual approaches do they compare with?\n"
            "Answer: multilingual NMT (MNMT)\n\n"
            "Example 3:\n"
            "Context: We train our models using AdamW optimizer with a learning rate of 3e-4 and a batch size of 32 on 8 A100 GPUs.\n"
            "Question: What optimizer was used for training?\n"
            "Answer: AdamW\n\n"
            "Example 4:\n"
            "Context: The dataset consists of 5,049 questions over 1,585 NLP papers, annotated by domain experts.\n"
            "Question: How many total questions are in the dataset?\n"
            "Answer: 5,049\n\n"
            "Example 5:\n"
            "Context: For evaluation, we compute bag-of-words F1 score and ROUGE-L against the annotated reference answers.\n"
            "Question: Which metrics are used for evaluation?\n"
            "Answer: bag-of-words F1 score and ROUGE-L\n\n"
            "Context:\n"
        ),
    ]
    sys_ids_variants = [tok(s, add_special_tokens=False)["input_ids"] for s in sys_variants]

    # ---- Build every request's prompt. NO pre-ingestion phase: unlike
    # concurrent_eval.py's Phase 1 (sequential, untimed, standalone
    # max_new_tokens=0 prefills via RagCorpus), every prompt here -- first
    # AND repeat occurrence of a document -- is only ever submitted as part
    # of a real, live, full request below, together with all the others. --
    prompts = []
    for qi, ex in enumerate(examples):
        q, golds, doc_text = ex[0], ex[1], ex[2]
        doc_parts = ex[3] if len(ex) > 3 else [doc_text]
        doc_ids = []
        for part in doc_parts:
            doc_ids.extend(tok(part, add_special_tokens=False)["input_ids"])
        sys_ids = sys_ids_variants[qi % len(sys_ids_variants)]
        q_text = f"\n\nQuestion: {q}" + base.ANSWER_INSTRUCTION
        prompt_ids = (sys_ids
                      + doc_ids
                      + tok(q_text, add_special_tokens=False)["input_ids"])
        prompts.append((qi, q, golds, prompt_ids))

    # ---- Untimed warmup: kernel compile/autotune only. Unlike
    # concurrent_eval.py, there is no single universal shared prefix to
    # pre-warm here (that would defeat the point -- see module docstring),
    # so this is just an unrelated dummy prompt for the kernel-compile cost.
    await engine.async_generate(
        input_ids=sys_ids_variants[0],
        sampling_params={"max_new_tokens": 4, "temperature": 0})

    # ---- Timed batch: this IS Phase 2 now, there is no separate Phase 1. --
    sem = asyncio.Semaphore(CONCURRENCY)
    t_batch0 = time.time()
    results = await asyncio.gather(*[
        run_one(engine, sem, qi, q, golds, pids)
        for (qi, q, golds, pids) in prompts
    ])
    wall_s = time.time() - t_batch0

    peak_mem = sampler.stop()

    results = sorted(results, key=lambda r: int(r["rid"].split("-")[-1]))
    lat = [r["latency_s"] for r in results]
    ttfts = [r["ttft_s"] for r in results]
    avg_cached = sum(r["cached_tokens"] or 0 for r in results) / len(results)
    avg_prompt = sum(r["prompt_tokens"] or 0 for r in results) / len(results)
    recompute_pct = round(100 * (1 - avg_cached / avg_prompt), 1) if avg_prompt else None
    real_recompute_pct, n_splice_events = base.compute_real_recompute_pct(
        base.SPLICE_DUMP_PATH, {r["rid"] for r in results})
    kept_by_rid = base.compute_kept_span_tokens_by_rid(
        base.SPLICE_DUMP_PATH, {r["rid"] for r in results})

    # Read BEFORE cleanup_splice_dump() deletes the file -- this is the
    # whole point of this script; report it whether or not anything else
    # about the run looks like concurrent_eval.py's numbers.
    ancestor_diag = _ancestor_diagnostic(
        base.SPLICE_DUMP_PATH, {r["rid"] for r in results})
    print("ANCESTOR_DIAG " + json.dumps(ancestor_diag), flush=True)

    engine.shutdown()
    base.cleanup_splice_dump()

    for r in results:
        pt = r["prompt_tokens"] or 0
        kept = min(kept_by_rid.get(r["rid"], 0), pt)
        forwarded_tokens = pt - kept
        r["forwarded_token_layers"] = forwarded_tokens * n_layers
        r["total_token_layers"] = pt * n_layers
        r["prefill_saved_frac"] = (round(1 - r["forwarded_token_layers"] / r["total_token_layers"], 4)
                                   if r["total_token_layers"] else None)
    saved_fracs = [r["prefill_saved_frac"] for r in results if r["prefill_saved_frac"] is not None]

    print("PILOT_RESULT " + json.dumps({
        "arm": ARM, "n": len(results),
        "dataset": DATASET,
        "concurrency": CONCURRENCY,
        "script": "concurrent_eval_NEW",
        "w_struct": os.environ["SGLANG_SPLICE_WSTRUCT"],
        "flags": {k: os.environ.get(k) for k in (
            "SGLANG_SPLICE_FOLD_ACCOUNTING_FIX", "SGLANG_DAG_SAFE_INSERT",
            "SGLANG_DAG_SPLIT_REINDEX",
            "SGLANG_DAG_HOP_AFTER_SPLIT", "SGLANG_DAG_SAME_POS_HOPS",
            "SGLANG_SPLICE_DSTRUCT_MODE", "SGLANG_SPLICE_PLAIN_INSERT",
            "SGLANG_SPLICE_CONTENT_INDEX_ONLY", "SGLANG_DAG_INPLACE_SHARE")},
        "max_total_num_tokens": pool_tokens,
        "max_new_tokens": base.MAX_NEW_TOKENS,
        "avg_f1": round(sum(r["f1"] for r in results) / len(results), 3),
        "avg_rouge_l": round(sum(r["rouge_l"] for r in results) / len(results), 3),
        "cached_tokens_legacy_do_not_plot": round(avg_cached, 1),
        "recompute_pct": recompute_pct,
        "real_recompute_pct": real_recompute_pct,
        "n_splice_events": n_splice_events,
        "avg_prefill_saved_frac": (round(statistics.mean(saved_fracs), 4)
                                   if saved_fracs else None),
        "wall_time_s": round(wall_s, 3),
        "throughput_req_s": round(len(results) / wall_s, 3),
        "avg_latency_s": round(statistics.mean(lat), 3),
        "p50_latency_s": round(pctl(lat, 50), 3),
        "p95_latency_s": round(pctl(lat, 95), 3),
        "avg_ttft_s": round(statistics.mean(ttfts), 3),
        "p50_ttft_s": round(pctl(ttfts, 50), 3),
        "p95_ttft_s": round(pctl(ttfts, 95), 3),
        "peak_gpu_mem_mib": peak_mem,
        "results": results,
    }))


if __name__ == "__main__":
    asyncio.run(amain())
