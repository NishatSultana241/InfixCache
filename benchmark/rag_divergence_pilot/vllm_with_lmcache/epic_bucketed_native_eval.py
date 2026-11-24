"""EPIC-native KV reuse under CONCURRENT serving, with length bucketing.

Supersedes epic_concurrent_native_eval.py.  Same mechanism, but handles
datasets whose prompt lengths vary widely (TriviaQA, NarrativeQA) instead of
only tightly-clustered ones (Qasper).

--------------------------------------------------------------------------
HOW CONCURRENCY IS OBTAINED WITHOUT MODIFYING THE ENGINE
--------------------------------------------------------------------------
EPIC keeps its reuse state in ONE place on the model object:

    LlamaModel.cache_fuse_metadata   (dict)
    LlamaModel.old_kvs               (list, one [K,V] pair per layer)

and llama.py:442 slices the flattened token buffer with a single global
`imp_indices`.  Two fused prefills in the same forward pass overwrite each
other; there is no request identity in the patched attention path.

We do not change that.  vLLM V0's scheduler makes each step either
ALL-prefill or ALL-decode (chunked prefill off), with a prefill budget of
`max_num_batched_tokens`.  Sizing that budget so exactly one prompt fits
gives one fused prefill per forward pass.  Everything else is ordinary
concurrent serving: up to `max_num_seqs` in flight, decode batched across
all of them, real queueing at the prefill stage.

--------------------------------------------------------------------------
WHY BUCKETING
--------------------------------------------------------------------------
"One prompt fits, two do not" requires

        max_prompt + max_new + 16  <  2 * min_prompt

within whatever set is served together.  Qasper satisfies this naturally.
TriviaQA does not: a short prompt and a long one can share a step, and the
run aborts on the guard in the execute_model hook.

So questions are sorted by length and greedily split into buckets that each
satisfy the inequality.  Each bucket is served by its own engine (the budget
is fixed at construction), and results are pooled afterwards weighted by
bucket size.  No padding, so reuse counts stay honest.

    EPIC_BUCKET unset  -> print BUCKET_PLAN and exit (planning pass)
    EPIC_BUCKET=<i>    -> serve bucket i only
    EPIC_BUCKET=all    -> serve every bucket in sequence, one engine each

--------------------------------------------------------------------------
COSTS THIS INTRODUCES -- report them, do not hide them
--------------------------------------------------------------------------
Donor KV cannot all live in HBM (~230 MiB per 1.8k-token prompt on
Mistral-7B), so bundles stage in pinned host memory and copy in per prefill.
That H2D copy is timed and reported as `avg_donor_h2d_ms`; it is a harness
artifact, so TTFT here is an upper bound on a resident-corpus implementation.

--------------------------------------------------------------------------
CONSTRAINTS INHERITED FROM THE FORK
--------------------------------------------------------------------------
  * tensor_parallel_size MUST be 1 -- metadata is a driver-process dict.
  * Llama-family models only (models/llama.py is the only patched model).
  * XFORMERS backend only.

Usage:
    python3 epic_bucketed_native_eval.py <approach> <n> <dataset> [conc]

    approach = normal | no-kvlink | kvlink-{1,5,10,15,20}
                                  | cacheblend-{1,5,10,15,20}
    conc     = max requests in flight (default 8)

Sweep:
    for c in 4 8 16 32; do
      for a in kvlink-15 cacheblend-15; do
        EPIC_BUCKET=all python3 epic_bucketed_native_eval.py "$a" 32 triviaqa $c
      done
    done &>> epic_conc_triviaqa_mistral.log
"""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")

import benchmark_vllm as base  # noqa: E402  (parses sys.argv[1..3] on import)

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

APPROACH = base.MODE
N = base.N
DATASET = base.DATASET
CONCURRENCY = int(sys.argv[4]) if len(sys.argv) > 4 else 8

VALID = (["normal", "no-kvlink"]
         + [f"cacheblend-{n}" for n in (20, 15, 10, 5, 1)]
         + [f"kvlink-{n}" for n in (20, 15, 10, 5, 1)]
         # proper mode: LegoLink-k as in the EPIC paper, first k TOKENS of every paragraph
         + [f"kvlinktok-{n}" for n in (32, 16, 8, 4, 2, 1)])

# The query is a donor by default: both LegoLink and CacheBlend treat the
# question as another independently-encoded chunk and rely on repair to fix
# it.  EPIC_GROUND_QUERY=1 instead excludes the query from the donor set and
# forces every query position into the repair set, so the question attends to
# the real document.  That is NOT what either paper does -- use it to
# diagnose ungrounded answers, not to report numbers.
GROUND_QUERY = os.environ.get("EPIC_GROUND_QUERY") == "1"
KVLINK_N_IS_PERCENT = os.environ.get("EPIC_KVLINK_N_IS_PERCENT") == "1"
KVLINK_INCLUDE_FIRST = os.environ.get("EPIC_KVLINK_INCLUDE_FIRST") == "1"
GPU_UTIL = float(os.environ.get("EPIC_GPU_UTIL", "0.85"))
# EPIC_TIMING=1 (proper mode): per-request repair breakdown, GPU synced --
# plan_ms (LegoLink position plan, CPU), install_ms (donor H2D + gather),
# select_ms (CacheBlend: layers up to the check layer, incl. its top-k) and
# prefill_ms (the whole fused prefill forward). The syncs add a little latency.
TIMING = os.environ.get("EPIC_TIMING") == "1"


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def inner_model(llm):
    return llm.llm_engine.model_executor.driver_worker.model_runner.model.model


def model_runner(llm):
    return llm.llm_engine.model_executor.driver_worker.model_runner


def build_llm(max_prompt_tokens, min_prompt_tokens):
    """Budget fits the longest prompt in this bucket but not two of the
    shortest.  max_model_len must come down with it -- vLLM refuses a budget
    smaller than the declared context length."""
    budget = max_prompt_tokens + base.MAX_NEW_TOKENS + 16

    if budget >= 2 * min_prompt_tokens:
        print(f"WARNING: budget {budget} >= 2x shortest prompt "
              f"({min_prompt_tokens}); two prompts may share a prefill step. "
              f"The execute_model hook will raise if that happens.",
              file=sys.stderr)

    return LLM(
        model=base.MODEL,
        enable_prefix_caching=False,
        block_size=base.BLOCK_SIZE,
        gpu_memory_utilization=GPU_UTIL,
        dtype="auto",
        tensor_parallel_size=1,
        enforce_eager=True,
        trust_remote_code=True,
        max_num_seqs=CONCURRENCY,
        max_num_batched_tokens=budget,
        max_model_len=budget,
        enable_chunked_prefill=False,
    )


def assert_supported(llm):
    m = inner_model(llm)
    if not hasattr(m, "cache_fuse_metadata"):
        sys.exit(f"FATAL: {type(m).__name__} does not route through the "
                 f"patched models/llama.py -- every EPIC flag would be "
                 f"silently ignored. Use Mistral / Llama / Yi.")
    return m


def imp_count(md):
    """Engine's own choice of repaired positions after a fused forward pass.
    Must be read post-hoc -- for cacheblend the engine picks this itself via
    top-k (xformers.py:532), so the harness's planned position list is not
    what happened."""
    imp = md.get("imp_indices")
    if imp is None:
        return None
    return imp.numel() if torch.is_tensor(imp) else len(imp)


def prefill_saved_stats(kind, prompt_len, applied, n_layers, n_check):
    """Forwarded token-layers, per UNIFY_REUSE_METRIC.md's slice-point
    formulas (see epic_native_eval.py's twin function for the llama.py line
    references). `applied` must be None, not guessed, when the engine's
    actual imp_indices count could not be captured post-forward-pass."""
    total = prompt_len * n_layers
    if kind == "normal":
        return total, total, 0.0
    if applied is None:
        return None, total, None
    if kind == "cacheblend":
        forwarded = prompt_len * n_check + applied * (n_layers - n_check)
    else:  # "kvlink" (covers both kvlink-N and no-kvlink)
        forwarded = applied * n_layers
    return forwarded, total, (1 - forwarded / total) if total else None


# --------------------------------------------------------------------------
# Prompt construction and bucketing
# --------------------------------------------------------------------------
def prompt_len(item):
    _, _, _, s, d, q = item
    return len(s) + len(d) + len(q)


def build_prepared(tok, examples):
    sys_text = "Answer using the context.\n\nContext:\n"
    sys_ids = tok(sys_text, add_special_tokens=False)["input_ids"]

    prepared = []
    for qi, (q, golds, doc_text) in enumerate(examples):
        doc_ids = tok(doc_text, add_special_tokens=False)["input_ids"]
        q_text = f"\n\nQuestion: {q}" + base.ANSWER_INSTRUCTION
        q_ids = tok(q_text, add_special_tokens=False)["input_ids"]
        prepared.append((qi, q, golds, sys_ids, doc_ids, q_ids))
    return prepared


def make_buckets(prepared, max_new):
    """Greedy length buckets satisfying max + max_new + 16 < 2 * min, so no
    two prompts in a bucket can share one prefill step."""
    order = sorted(prepared, key=prompt_len)
    buckets, cur = [], []
    for item in order:
        trial = cur + [item]
        lens = [prompt_len(p) for p in trial]
        if max(lens) + max_new + 16 < 2 * min(lens):
            cur = trial
        else:
            if cur:
                buckets.append(cur)
            cur = [item]
    if cur:
        buckets.append(cur)
    return buckets


# --------------------------------------------------------------------------
# Donor collection (Phase 1, sequential -- 'collect' is global too)
# --------------------------------------------------------------------------
def collect_bundle(llm, m, donor_chunks, pad_tokens):
    """Prefill each donor chunk alone, harvest layer.self_attn.hack_kv, and
    concatenate into full-prompt-length K,V staged on the host.

    `pad_tokens` zero rows cover any trailing region that is NOT a donor (the
    query, under GROUND_QUERY).  Those rows are overwritten by
    `key_old[imp_indices] = key` during the fused pass, so their contents
    never reach attention."""
    md = m.cache_fuse_metadata
    md["kvlink"] = None
    md["check"] = False

    ks = [[] for _ in m.layers]
    vs = [[] for _ in m.layers]

    md["collect"] = True
    try:
        for ids in donor_chunks:
            llm.generate(TokensPrompt(prompt_token_ids=ids),
                         SamplingParams(max_tokens=1, temperature=0),
                         use_tqdm=False)
            for i, layer in enumerate(m.layers):
                hk = layer.self_attn.hack_kv
                if not hk:
                    raise RuntimeError(f"layer {i}: hack_kv empty -- the "
                                       f"collect flag was not honoured")
                ks[i].append(hk[0].detach())
                vs[i].append(hk[1].detach())
    finally:
        md["collect"] = False

    bundle = []
    for i in range(len(m.layers)):
        k = torch.cat(ks[i], dim=0)
        v = torch.cat(vs[i], dim=0)
        if pad_tokens:
            k = torch.cat([k, k.new_zeros((pad_tokens,) + k.shape[1:])], dim=0)
            v = torch.cat([v, v.new_zeros((pad_tokens,) + v.shape[1:])], dim=0)
        bundle.append((k.to("cpu", copy=True).pin_memory(),
                       v.to("cpu", copy=True).pin_memory()))
    return bundle


def repair_positions(spans, k, total_len, forced):
    """Positions forwarded in the fused pass. The final prompt token must be
    present and last -- model_runner reads logits from the final row of the
    sliced hidden states."""
    pos = set(forced)
    if k > 0:
        use = spans if KVLINK_INCLUDE_FIRST else spans[1:]
        for (start, end) in use:
            take = (max(1, int((end - start) * k / 100.0))
                    if KVLINK_N_IS_PERCENT else min(k, end - start))
            pos.update(range(start, start + take))
    pos.add(total_len - 1)
    return sorted(pos)


# --------------------------------------------------------------------------
# Per-prefill state installation
# --------------------------------------------------------------------------
class DonorRegistry:
    def __init__(self):
        self.by_key = {}
        self.applied_by_key = {}   # key -> engine's post-hoc imp_indices count
        self.h2d_ms = []
        self.installs = 0
        self.misses = 0
        self.max_prefills_per_step = 0
        self.prefill_steps = 0

    @staticmethod
    def key_of(token_ids):
        return hash((len(token_ids), tuple(token_ids[:64]),
                     tuple(token_ids[-64:])))

    def add(self, token_ids, bundle, imp_positions, kind, recomp_ratio):
        self.by_key[self.key_of(token_ids)] = {
            "bundle": bundle,
            "imp": imp_positions,
            "kind": kind,
            "recomp_ratio": recomp_ratio,
        }


def install_hook(llm, m, registry):
    runner = model_runner(llm)
    original = runner.execute_model

    def patched(*args, **kwargs):
        model_input = args[0] if args else kwargs.get("model_input")
        attn = getattr(model_input, "attn_metadata", None)
        n_prefill = getattr(attn, "num_prefills", 0) or 0

        key = None
        entry = None
        if n_prefill:
            registry.prefill_steps += 1
            registry.max_prefills_per_step = max(
                registry.max_prefills_per_step, n_prefill)
            if n_prefill > 1:
                raise RuntimeError(
                    f"{n_prefill} prefills batched into one forward pass -- "
                    f"EPIC's global cache_fuse_metadata cannot survive this. "
                    f"This bucket's length spread is too wide; re-plan "
                    f"buckets or lower max_num_batched_tokens.")

            toks = model_input.input_tokens.tolist()
            key = DonorRegistry.key_of(toks)
            entry = registry.by_key.get(key)
            md = m.cache_fuse_metadata
            md["kvlink"] = None
            md["check"] = False
            md["collect"] = False

            if entry is None:
                registry.misses += 1          # warm-up or untracked prompt
            elif entry["kind"] == "normal":
                pass                          # plain full prefill
            else:
                t0 = time.perf_counter()
                m.old_kvs = [[k.to("cuda", non_blocking=True),
                              v.to("cuda", non_blocking=True)]
                             for (k, v) in entry["bundle"]]
                torch.cuda.synchronize()
                registry.h2d_ms.append((time.perf_counter() - t0) * 1e3)

                if entry["kind"] == "cacheblend":
                    md["check"] = True
                    md["recomp_ratio"] = entry["recomp_ratio"]
                    md["recomp_ratios"] = [entry["recomp_ratio"]]
                else:                          # kvlink / no-kvlink
                    md["kvlink"] = torch.tensor(entry["imp"],
                                                dtype=torch.long,
                                                device="cuda")
                registry.installs += 1

        result = original(*args, **kwargs)

        # Post-hoc capture, per UNIFY_REUSE_METRIC.md: read what the engine
        # actually applied, after the fused forward pass, before anything
        # else touches cache_fuse_metadata.
        if entry is not None and entry["kind"] != "normal":
            registry.applied_by_key[key] = imp_count(m.cache_fuse_metadata)

        return result

    runner.execute_model = patched
    return original


# --------------------------------------------------------------------------
# Concurrent driver
# --------------------------------------------------------------------------
def serve(engine, tasks):
    """Add every request up front and pump the engine. In-flight count is
    bounded by max_num_seqs, so this is closed-loop at that concurrency."""
    state = {}
    for rid, prompt_ids, sp, extra in tasks:
        engine.add_request(rid, TokensPrompt(prompt_token_ids=prompt_ids), sp)
        state[rid] = {"t0": time.time(), "ttft": None, "extra": extra}

    done = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            st = state.get(out.request_id)
            if st is None:
                continue
            now = time.time()
            if st["ttft"] is None and out.outputs and out.outputs[0].token_ids:
                st["ttft"] = now - st["t0"]
            if out.finished:
                done[out.request_id] = {"ttft": st["ttft"],
                                        "latency": now - st["t0"],
                                        "out": out,
                                        "extra": st["extra"]}
    return done


def run_prepared(approach, prepared, bucket_id, n_buckets):
    lens = [prompt_len(p) for p in prepared]
    max_prompt, min_prompt = max(lens), min(lens)

    llm = build_llm(max_prompt, min_prompt)
    m = assert_supported(llm)
    engine = llm.llm_engine
    n_layers = len(m.layers)
    n_check = max(m.cache_fuse_metadata.get("check_layers", [1])) + 1

    sys_ids = prepared[0][3]
    llm.generate(TokensPrompt(prompt_token_ids=sys_ids),
                 SamplingParams(max_tokens=4, temperature=0), use_tqdm=False)

    registry = DonorRegistry()
    if "-" in approach:
        kind_raw, n_raw = approach.split("-", 1)
        n = int(n_raw) if n_raw.isdigit() else 0
        kind = "cacheblend" if kind_raw == "cacheblend" else "kvlink"
    else:
        kind, n = ("normal" if approach == "normal" else "kvlink"), 0

    # ---- Phase 1: donor collection, sequential ---------------------------
    tasks = []
    for (qi, q, golds, s_ids, d_ids, q_ids) in prepared:
        prompt_ids = s_ids + d_ids + q_ids
        spans, cur = [], 0
        for c in (s_ids, d_ids, q_ids):
            spans.append((cur, cur + len(c)))
            cur += len(c)

        if approach == "normal":
            registry.add(prompt_ids, None, [], "normal", 0.0)
            expected = 0
        else:
            donors = [s_ids, d_ids] if GROUND_QUERY else [s_ids, d_ids, q_ids]
            pad = len(q_ids) if GROUND_QUERY else 0
            bundle = collect_bundle(llm, m, donors, pad)

            forced = list(range(*spans[2])) if GROUND_QUERY else []
            k = 0 if approach == "no-kvlink" else n
            imp = repair_positions(spans, k, len(prompt_ids), forced)
            registry.add(prompt_ids, bundle, imp, kind, n / 100.0)
            expected = len(imp)

        tasks.append((f"q-{qi}", prompt_ids,
                      SamplingParams(max_tokens=base.MAX_NEW_TOKENS,
                                     temperature=0),
                      {"qi": qi, "q": q, "golds": golds,
                       "prompt_tokens": len(prompt_ids),
                       "reused": 0 if approach == "normal" else len(d_ids),
                       "expected_repair": expected,
                       "kind": kind,
                       "prompt_key": DonorRegistry.key_of(prompt_ids)}))

    # ---- Phase 2: concurrent serving -------------------------------------
    install_hook(llm, m, registry)
    t0 = time.time()
    served = serve(engine, tasks)
    wall = time.time() - t0

    results = []
    for rid, r in served.items():
        e = r["extra"]
        text = r["out"].outputs[0].text
        best = base.score_against_golds(text, e["golds"])

        applied = registry.applied_by_key.get(e["prompt_key"])
        if applied is None and e["kind"] == "kvlink":
            applied = e["expected_repair"]   # exact by construction (explicit positions)
        forwarded, total, saved_frac = prefill_saved_stats(
            e["kind"], e["prompt_tokens"], applied, n_layers, n_check)

        results.append({
            "qi": e["qi"], "q": e["q"], "gold": best["gold"],
            "pred": text.strip(), "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3), "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": e["prompt_tokens"],
            "reused_tokens": e["reused"],
            "repaired_tokens": e["expected_repair"],
            "applied_imp_tokens": applied,
            "planned_imp_tokens": e["expected_repair"],
            "forwarded_token_layers": forwarded,
            "total_token_layers": total,
            "prefill_saved_frac": round(saved_frac, 4) if saved_frac is not None else None,
            "latency_s": round(r["latency"], 3),
            "ttft_s": round(r["ttft"], 3) if r["ttft"] is not None else None,
        })
    results.sort(key=lambda x: x["qi"])

    lat = [r["latency_s"] for r in results]
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    reused = [r["reused_tokens"] for r in results]
    repaired = [r["repaired_tokens"] for r in results]
    frac = [rp / ru for rp, ru in zip(repaired, reused) if ru] or [0.0]
    applied_imp = [r["applied_imp_tokens"] for r in results if r["applied_imp_tokens"] is not None]
    saved_fracs = [r["prefill_saved_frac"] for r in results if r["prefill_saved_frac"] is not None]
    fwd_layers = [r["forwarded_token_layers"] for r in results if r["forwarded_token_layers"] is not None]
    tot_layers = [r["total_token_layers"] for r in results]

    print("PILOT_RESULT " + json.dumps({
        "arm": approach, "n": len(results),
        "dataset": DATASET, "model": base.MODEL,
        "engine": "vllm_epic",
        "epic_native_reuse": approach != "normal",
        "concurrency": CONCURRENCY,
        "tensor_parallel_size": 1,
        "max_new_tokens": base.MAX_NEW_TOKENS,
        # --- bucketing ----------------------------------------------------
        "bucket_id": bucket_id,
        "n_buckets": n_buckets,
        "bucket_prompt_len_min": min_prompt,
        "bucket_prompt_len_max": max_prompt,
        # --- integrity of the serialization invariant ---------------------
        "prefill_steps": registry.prefill_steps,
        "max_prefills_per_step": registry.max_prefills_per_step,
        "donor_installs": registry.installs,
        "donor_misses": registry.misses,
        "avg_donor_h2d_ms": (round(statistics.mean(registry.h2d_ms), 2)
                             if registry.h2d_ms else None),
        "assumptions": {"ground_query": GROUND_QUERY,
                        "kvlink_n_is_percent": KVLINK_N_IS_PERCENT,
                        "kvlink_include_first": KVLINK_INCLUDE_FIRST},
        # --- results ------------------------------------------------------
        "avg_f1": round(sum(r["f1"] for r in results) / len(results), 3),
        "avg_rouge_l": round(sum(r["rouge_l"] for r in results) / len(results), 3),
        "reused_tokens_legacy_do_not_plot": round(sum(reused) / len(results), 1),
        "avg_repaired_tokens": round(sum(repaired) / len(results), 1),
        "avg_repair_frac_of_span": round(sum(frac) / len(frac), 4),
        "avg_applied_imp_tokens": (round(statistics.mean(applied_imp), 1)
                                   if applied_imp else None),
        "avg_forwarded_token_layers": (round(statistics.mean(fwd_layers), 1)
                                       if fwd_layers else None),
        "avg_total_token_layers": round(statistics.mean(tot_layers), 1),
        "avg_prefill_saved_frac": (round(statistics.mean(saved_fracs), 4)
                                   if saved_fracs else None),
        "wall_time_s": round(wall, 3),
        "throughput_req_s": round(len(results) / wall, 3),
        "avg_latency_s": round(statistics.mean(lat), 3),
        "p95_latency_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3),
        "avg_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else None,
        "p95_ttft_s": (round(sorted(ttfts)[int(0.95 * (len(ttfts) - 1))], 3)
                       if ttfts else None),
        "results": results,
    }), flush=True)


# --------------------------------------------------------------------------
# EPIC_PROMPTS=<dump.json>: replay DAG_SPLICE/proper_concurrent_eval.py's
# shared-paragraph workload (PROPER_DUMP_PROMPTS), apples to apples with the
# SGLang arms and proper_concurrent_vllm_eval.py:
#   * the exact token-id prompts, model and max_new_tokens of the dump;
#   * only paragraphs are reused (each encoded alone, once -- EPIC's offline
#     corpus precompute, untimed); every other token (preamble, question,
#     instruction) is recomputed fresh, as in the SGLang arms;
#   * <kind>-N recomputes N% of the reused paragraph tokens on top of that:
#     kvlink-N = the first N% of every paragraph (EPIC's LegoLink),
#     cacheblend-N = the top-N% by V deviation at the check layer (fresh text
#     is given zero donor rows, so it always ranks first and the ratio is
#     raised by its size); no-kvlink = 0%; normal = full prefill, no reuse;
#   * same scheduling: groups in order, CONCURRENCY // (GROUP - 1) at a time,
#     each group's wave-1 request first, then its wave-2 members, at most
#     CONCURRENCY in flight. EPIC's reuse state is one global slot, so a new
#     request is admitted only once the previous one has finished its prefill
#     (one prefill per forward pass, as the bucketed engine above enforces);
#     TTFT counts from when a request is ready, so that wait is included;
#   * same scoring and the same PILOT_RESULT fields (wave1 / wave2 summaries).
# Usage: EPIC_PROMPTS=prompts_musique_yi.json python3 epic_bucketed_native_eval.py <approach> <n> <dataset> <conc>
# --------------------------------------------------------------------------
def _pctl(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))]


def _wave_summary(rs, wall_s):
    lat = [r["latency_s"] for r in rs]
    ttfts = [r["ttft_s"] for r in rs]
    return {
        "n": len(rs),
        "avg_f1": round(statistics.mean(r["f1"] for r in rs), 3),
        "wall_time_s": round(wall_s, 3),
        "throughput_req_s": round(len(rs) / wall_s, 3),
        "avg_latency_s": round(statistics.mean(lat), 3),
        "p95_latency_s": round(_pctl(lat, 95), 3),
        "avg_ttft_s": round(statistics.mean(ttfts), 3),
        "p50_ttft_s": round(_pctl(ttfts, 50), 3),
        "p95_ttft_s": round(_pctl(ttfts, 95), 3),
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rs), 1),
        "repair_pct_of_reused": (round(100 * sum(r["repaired_para_tokens"] or 0 for r in rs)
                                       / max(1, sum(r["para_tokens"] for r in rs)), 1)
                                 if all(r["repaired_para_tokens"] is not None for r in rs)
                                 else None),
    }


def run_proper(approach, dump):
    # PROPER_FOLLOWUP dumps: wave-3 turns are appended and released when their
    # turn 1 (after_qi) finishes; they are not group members for scheduling
    n_main = len(dump["prompts"])
    prompts = dump["prompts"] + dump.get("followups", [])
    qi_index = {p["qi"]: i for i, p in enumerate(prompts)}
    followup_of = {qi_index[f["after_qi"]]: i for i, f in enumerate(prompts) if "after_qi" in f}
    base.MODEL = dump["model"]
    if not os.path.isdir(base.MODEL) and os.environ.get("HF_HUB_OFFLINE") == "1":
        # EPIC's vLLM fork asks the Hub for config.json even when the model is
        # cached, which fails offline; serve it from the local snapshot instead.
        # (hub 0.36's snapshot_download / hf_hub_download both fail offline here)
        # base (vllm_cacheblend_eval) repoints HF_HOME to hf_cache_vllm_baseenv,
        # which lacks Llama-3.1 since the 2026-10-19 wipe; check the main cache too
        name = "models--" + base.MODEL.replace("/", "--")
        repo = next(r for r in (os.path.join(h, "hub", name) for h in
                    (os.environ.get("HF_HOME", ""), "/workspace/hf_cache"))
                    if os.path.exists(os.path.join(r, "refs", "main")))
        base.MODEL = os.path.join(repo, "snapshots", open(os.path.join(repo, "refs", "main")).read().strip())
    base.MAX_NEW_TOKENS = max_new = dump["max_new_tokens"]
    group_size = dump["group"]
    lens = [len(p["ids"]) for p in prompts]
    budget = max(lens) + max_new + 16

    llm = LLM(model=base.MODEL, enable_prefix_caching=False, block_size=base.BLOCK_SIZE,
              gpu_memory_utilization=GPU_UTIL, dtype="auto", tensor_parallel_size=1,
              enforce_eager=True, trust_remote_code=True, max_num_seqs=CONCURRENCY,
              max_num_batched_tokens=budget, max_model_len=budget,
              enable_chunked_prefill=False)
    m = assert_supported(llm)
    engine = llm.llm_engine
    n_layers = len(m.layers)
    n_check = max(m.cache_fuse_metadata.get("check_layers", [1])) + 1
    llm.generate(TokensPrompt(prompt_token_ids=AutoTokenizer.from_pretrained(base.MODEL)(
                     "Warm up.", add_special_tokens=False)["input_ids"]),
                 SamplingParams(max_tokens=4, temperature=0), use_tqdm=False)

    if "-" in approach:
        kind_raw, n_raw = approach.split("-", 1)
        pct = int(n_raw) if n_raw.isdigit() else 0
        kind = "cacheblend" if kind_raw == "cacheblend" else "kvlink"
    else:
        kind_raw, kind, pct = approach, ("normal" if approach == "normal" else "kvlink"), 0
    per_token = kind_raw == "kvlinktok"  # pct is then a token count per paragraph

    # ---- Phase 1: encode every distinct paragraph alone, once (untimed) ----
    para_kv = {}  # token tuple -> pinned host tensor [layers, 2, len, ...]
    para_enc_s = {}  # token tuple -> seconds its encode took (charged below)
    plans = []    # per prompt: (spans [(kind, start, end)], para pieces [(start, key)])
    for p in prompts:
        spans, pieces, cur = [], [], 0
        for kind_s, n in p["segments"]:
            spans.append((kind_s, cur, cur + n))
            if kind_s == "para":
                pieces.append((cur, tuple(p["ids"][cur:cur + n])))
            cur += n
        plans.append((spans, pieces))
    t_collect = time.time()
    if kind != "normal":
        md = m.cache_fuse_metadata
        md["kvlink"], md["check"], md["collect"] = None, False, True
        try:
            for _, pieces in plans:
                for _, key in pieces:
                    if key in para_kv:
                        continue
                    t_enc = time.time()
                    llm.generate(TokensPrompt(prompt_token_ids=list(key)),
                                 SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
                    para_kv[key] = torch.stack([
                        torch.stack([layer.self_attn.hack_kv[0], layer.self_attn.hack_kv[1]])
                        for layer in m.layers]).to("cpu").pin_memory()
                    para_enc_s[key] = time.time() - t_enc
        finally:
            md["collect"] = False
    collect_s = time.time() - t_collect

    # ---- per-prompt repair plan ------------------------------------------
    registry = DonorRegistry()
    entries = []
    for p, (spans, pieces) in zip(prompts, plans):
        L = len(p["ids"])
        n_text = sum(e - s for k_s, s, e in spans if k_s == "text")
        n_para = L - n_text
        entry = {"kind": kind, "pieces": pieces, "L": L, "n_text": n_text, "n_para": n_para,
                 "imp": [], "recomp_ratio": 0.0, "timing": {}}
        t_plan = time.perf_counter()
        if kind == "kvlink":
            pos = set(range(L - 1, L))
            for k_s, s, e in spans:
                if k_s == "text":
                    pos.update(range(s, e))
                elif pct > 0:
                    take = min(pct, e - s) if per_token else max(1, -(-(e - s) * pct // 100))
                    pos.update(range(s, s + take))
            entry["imp"] = sorted(pos)
        elif kind == "cacheblend":
            # zero donor rows on the text make it rank first in the top-k, which
            # runs over all rows but the last (always kept; it is text too)
            entry["recomp_ratio"] = min(1.0, (n_text - 1 + pct / 100.0 * n_para) / max(1, L - 1))
        entry["timing"]["plan_ms"] = (time.perf_counter() - t_plan) * 1e3
        registry.by_key[DonorRegistry.key_of(p["ids"])] = entry
        entries.append(entry)

    # ---- hook: install this prompt's donor KV before its fused prefill ----
    runner = model_runner(llm)
    original = runner.execute_model
    applied = {}

    # CacheBlend's selection runs inside the forward: every token through the
    # layers up to the check layer, then the top-k by V deviation there
    sel = {"on": False, "t0": None, "ms": None}  # on: inside a timed prefill forward
    if TIMING:
        last_check = max(m.cache_fuse_metadata["check_layers"])

        def sel_start(module, inputs):
            if sel["on"] and m.cache_fuse_metadata["check"]:
                torch.cuda.synchronize()
                sel["t0"] = time.perf_counter()

        def sel_end(module, inputs, output):
            if sel["on"] and sel["t0"] is not None:
                torch.cuda.synchronize()
                sel["ms"] = (time.perf_counter() - sel["t0"]) * 1e3
                sel["t0"] = None

        m.layers[0].register_forward_pre_hook(sel_start)
        m.layers[last_check].register_forward_hook(sel_end)

    def patched(*args, **kwargs):
        model_input = args[0] if args else kwargs.get("model_input")
        attn = getattr(model_input, "attn_metadata", None)
        n_prefill = getattr(attn, "num_prefills", 0) or 0
        entry = key = None
        if n_prefill:
            registry.prefill_steps += 1
            registry.max_prefills_per_step = max(registry.max_prefills_per_step, n_prefill)
            if n_prefill > 1:
                raise RuntimeError(f"{n_prefill} prefills in one forward pass; EPIC's "
                                   f"global cache_fuse_metadata cannot survive this")
            key = DonorRegistry.key_of(model_input.input_tokens.tolist())
            entry = registry.by_key.get(key)
            md = m.cache_fuse_metadata
            md["kvlink"], md["check"], md["collect"] = None, False, False
            if entry is None:
                registry.misses += 1
            elif entry["kind"] != "normal":
                t0 = time.perf_counter()
                first = next(iter(para_kv.values()))
                buf = torch.zeros((first.shape[0], 2, entry["L"]) + tuple(first.shape[3:]),
                                  dtype=first.dtype, device="cuda")
                for start, pkey in entry["pieces"]:
                    piece = para_kv[pkey].to("cuda", non_blocking=True)
                    buf[:, :, start:start + piece.shape[2]] = piece
                m.old_kvs = [[buf[i, 0], buf[i, 1]] for i in range(buf.shape[0])]
                torch.cuda.synchronize()
                registry.h2d_ms.append((time.perf_counter() - t0) * 1e3)
                if entry["kind"] == "cacheblend":
                    md["check"] = True
                    md["recomp_ratio"] = entry["recomp_ratio"]
                    md["recomp_ratios"] = [entry["recomp_ratio"]]
                else:
                    md["kvlink"] = torch.tensor(entry["imp"], dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                entry["timing"]["install_ms"] = (time.perf_counter() - t0) * 1e3
                registry.installs += 1
        if TIMING and entry is not None:
            torch.cuda.synchronize()
            t_fwd = time.perf_counter()
            sel["ms"], sel["on"] = None, True
        result = original(*args, **kwargs)
        if TIMING and entry is not None:
            sel["on"] = False
            torch.cuda.synchronize()
            entry["timing"]["prefill_ms"] = (time.perf_counter() - t_fwd) * 1e3
            if sel["ms"] is not None:
                entry["timing"]["select_ms"] = sel["ms"]
        if entry is not None and entry["kind"] != "normal":
            applied[key] = imp_count(m.cache_fuse_metadata)
        return result

    runner.execute_model = patched

    # ---- Phase 2: grouped, wave-ordered concurrent serving (timed) ---------
    # EVAL_IGNORE_EOS=1: equal output length (see DAG_SPLICE/proper_concurrent_eval.py)
    sp = SamplingParams(max_tokens=max_new, temperature=0,
                        ignore_eos=os.environ.get("EVAL_IGNORE_EOS") == "1")
    by_group = {}
    for i, p in enumerate(prompts[:n_main]):
        by_group.setdefault(p["group"], []).append(i)
    group_order = list(by_group)
    seq = dump.get("sequential", False)  # MT-RAG: a group's turns in order
    max_groups = int(os.environ.get("PROPER_GROUP_CONCURRENCY",
                                    CONCURRENCY if seq else max(1, CONCURRENCY // max(1, group_size - 1))))
    ready, state, done = [], {}, {}
    awaiting_prefill = set()
    pending_wave2 = {}
    next_group = 0

    def activate_group():
        nonlocal next_group
        if next_group < len(group_order):
            members = by_group[group_order[next_group]]
            next_group += 1
            ready.append((members[0], time.time()))
            if seq:  # each turn releases the next one
                for a, b in zip(members, members[1:]):
                    pending_wave2[a] = [b]
            else:
                pending_wave2[members[0]] = members[1:]

    for _ in range(max_groups):
        activate_group()
    t_wall = time.time()
    while ready or engine.has_unfinished_requests():
        while ready and not awaiting_prefill and len(state) - len(done) < CONCURRENCY:
            i, t_ready = ready.pop(0)
            rid = f"{approach}-{prompts[i]['qi']}"
            engine.add_request(rid, TokensPrompt(prompt_token_ids=prompts[i]["ids"]), sp)
            state[rid] = {"i": i, "t0": t_ready, "ttft": None}
            awaiting_prefill.add(rid)
        if not engine.has_unfinished_requests():
            continue
        for out in engine.step():
            st = state.get(out.request_id)
            if st is None:
                continue
            now = time.time()
            if st["ttft"] is None and out.outputs and out.outputs[0].token_ids:
                st["ttft"] = now - st["t0"]
                awaiting_prefill.discard(out.request_id)
            if out.finished:
                awaiting_prefill.discard(out.request_id)
                done[out.request_id] = {"latency": now - st["t0"], "out": out, **st}
                i = st["i"]
                if i in pending_wave2:             # a wave-1 request: release its group
                    for j in pending_wave2.pop(i):
                        ready.append((j, now))
                if i in followup_of:               # turn 1 done: send its turn 2
                    ready.append((followup_of[i], now))
                g = prompts[i]["group"]
                need = by_group[g] + [followup_of[j] for j in by_group[g] if j in followup_of]
                if i < n_main or i in followup_of.values():
                    if all(f"{approach}-{prompts[j]['qi']}" in done for j in need):
                        activate_group()
    wall = time.time() - t_wall

    # Encoding charged online: each paragraph's (untimed) encode is added to the
    # TTFT and latency of the first request, in arrival order, that uses it --
    # what the SGLang / vLLM arms pay when a wave-1 request prefills a paragraph
    # inside the timed run. Serial, so an upper bound under concurrency.
    charge, seen = {}, set()
    for rid, r in sorted(done.items(), key=lambda kv: kv[1]["t0"]):
        c = 0.0
        for _, pkey in entries[r["i"]]["pieces"]:
            if pkey not in seen:
                seen.add(pkey)
                c += para_enc_s.get(pkey, 0.0)
        charge[rid] = c

    results = []
    for rid, r in done.items():
        p, e = prompts[r["i"]], entries[r["i"]]
        text = r["out"].outputs[0].text.strip()
        best = base.score_against_golds(text, p["golds"])
        app = applied.get(DonorRegistry.key_of(p["ids"]))
        if app is None and e["kind"] == "kvlink":
            app = len(e["imp"])
        # applied positions = all fresh text (the last token included) + repaired paragraph tokens
        rep = None if e["kind"] == "normal" or app is None else max(0, app - e["n_text"])
        forwarded, total, saved = prefill_saved_stats(e["kind"], e["L"], app, n_layers, n_check)
        results.append({
            "rid": rid, "q": p["q"], "gold": best["gold"], "golds": p["golds"],
            "pred": text, "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3), "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": e["L"], "para_tokens": e["n_para"], "text_tokens": e["n_text"],
            "applied_imp_tokens": app,
            "repaired_para_tokens": e["n_para"] if e["kind"] == "normal" else rep,
            "prefill_saved_frac": round(saved, 4) if saved is not None else None,
            "latency_s": round(r["latency"], 3), "ttft_s": round(r["ttft"], 3),
            "encode_charged_s": round(charge[rid], 3),
            "latency_charged_s": round(r["latency"] + charge[rid], 3),
            "ttft_charged_s": round(r["ttft"] + charge[rid], 3),
            "wave": p["wave"], "group": p["group"], "n_paragraphs": p["n_paragraphs"],
            "question_first": p["layout"] == "first", "layout": p["layout"],
            **({"timing_ms": {k: round(v, 3) for k, v in e["timing"].items()}} if TIMING else {}),
        })
    results.sort(key=lambda r: int(r["rid"].split("-")[-1]))
    waves = {"wall_time_s": round(wall, 3), "throughput_req_s": round(len(results) / wall, 3)}
    for wave in ((1, 2, 3) if followup_of else (1, 2)):
        waves[f"wave{wave}"] = _wave_summary([r for r in results if r["wave"] == wave], wall)
        print(f"[WAVE {wave}] " + json.dumps(waves[f"wave{wave}"]), flush=True)
    print("PILOT_RESULT " + json.dumps({
        "arm": f"epic_{approach}", "engine": "vllm_epic", "n": len(results),
        "dataset": dump["dataset"], "model": base.MODEL, "concurrency": CONCURRENCY,
        "script": "epic_bucketed_native_eval:proper",
        "workload": {k: dump[k] for k in ("group", "own_distractors", "question_first",
                                          "seed", "order", "paragraphs", "shared_paragraphs")},
        "max_new_tokens": max_new, "max_num_batched_tokens": budget,
        "gpu_memory_utilization": GPU_UTIL,
        "paragraph_encode_s": round(collect_s, 1), "distinct_paragraphs": len(para_kv),
        "wall_time_charged_s": round(wall + collect_s, 3),
        "prefill_steps": registry.prefill_steps,
        "max_prefills_per_step": registry.max_prefills_per_step,
        "donor_installs": registry.installs, "donor_misses": registry.misses,
        "avg_donor_h2d_ms": (round(statistics.mean(registry.h2d_ms), 2)
                             if registry.h2d_ms else None),
        "avg_f1": round(statistics.mean(r["f1"] for r in results), 3),
        **waves,
        "results": results,
    }), flush=True)


def main():
    if APPROACH not in VALID:
        sys.exit(f"approach must be one of {VALID}, got {APPROACH!r}")

    if os.environ.get("EPIC_PROMPTS"):
        with open(os.environ["EPIC_PROMPTS"]) as f:
            run_proper(APPROACH, json.load(f))
        return

    tok = AutoTokenizer.from_pretrained(base.MODEL, add_bos_token=True)
    prepared = build_prepared(tok, base.load_examples(N))
    buckets = make_buckets(prepared, base.MAX_NEW_TOKENS)

    want = os.environ.get("EPIC_BUCKET")

    if want is None:
        plan = [{"bucket": i, "n": len(b),
                 "min": min(prompt_len(p) for p in b),
                 "max": max(prompt_len(p) for p in b)}
                for i, b in enumerate(buckets)]
        print("BUCKET_PLAN " + json.dumps(plan), flush=True)
        print(f"\n{len(buckets)} bucket(s) for {DATASET} n={N}. Serve one per "
              f"process:\n"
              f"  for b in $(seq 0 {len(buckets)-1}); do EPIC_BUCKET=$b "
              f"python3 {os.path.basename(__file__)} {APPROACH} {N} {DATASET} "
              f"{CONCURRENCY}; done\n"
              f"or EPIC_BUCKET=all to run them in sequence (one engine each).\n"
              f"Pool the per-bucket PILOT_RESULTs weighted by n.",
              file=sys.stderr)
        return

    if want == "all":
        for i, b in enumerate(buckets):
            run_prepared(APPROACH, b, i, len(buckets))
        return

    i = int(want)
    if not 0 <= i < len(buckets):
        sys.exit(f"EPIC_BUCKET={i} out of range (0..{len(buckets)-1})")
    run_prepared(APPROACH, buckets[i], i, len(buckets))


if __name__ == "__main__":
    main()
