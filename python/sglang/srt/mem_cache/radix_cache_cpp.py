from __future__ import annotations

import logging
import os
import re
import sys
import time

_TAG_DEBUG = os.environ.get("SGLANG_DAG_TAG_DEBUG") == "1"
from types import SimpleNamespace
from typing import TYPE_CHECKING, List, Optional, Set

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.bucket_namespace import set_request_bucket
from sglang.srt.mem_cache.cpp_radix_tree.radix_tree import (
    IOHandle,
    RadixTreeCpp,
    TreeNodeCpp,
)
from sglang.srt.constants import NO_REUSE_RID_PREFIX
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache import divergence as divergence_mod
from sglang.srt.mem_cache.dag_splice import (
    SGLANG_DAG_VERSIONS,
    SGLANG_SPLICE_CONTENT_INDEX_ONLY,
    SGLANG_SPLICE_HEAD_PROBE,
    SGLANG_SPLICE_HEAD_PROBE_TOKENS,
    SGLANG_SPLICE_DISABLE_DAG_MERGE,
    SGLANG_SPLICE_DIVERGENCE_ENABLE,
    SGLANG_SPLICE_FRONT_REPAIR,
    SGLANG_SPLICE_INTERIOR_REPAIR,
    SGLANG_SPLICE_GAP_INPLACE,
    SGLANG_SPLICE_MIN_REUSE,
    SGLANG_SPLICE_PLAIN_INSERT,
    SGLANG_SPLICE_REPAIR_EVERY_SPLICE,
    SGLANG_SPLICE_REPAIR_CHAIN,
    SGLANG_SPLICE_CHAIN_TRIE,
    SGLANG_SPLICE_SCATTER_ENABLE,
    SGLANG_SPLICE_TREE_SIZE_DUMP,
    VERSION_BUILD_RID_PREFIX,
    _dump_jsonl,
    _pick_version,
    head_probe_deviation,
    head_probe_d,
    SGLANG_SPLICE_CTX_JACCARD,
    ctx_jaccard,
    jaccard_d,
    SGLANG_SPLICE_PROFILE_SELECT,
    profile_split,
    SGLANG_SPLICE_JUNCTION,
    SGLANG_SPLICE_JUNCTION_SCORE,
    junction_distance,
    _score_and_partition,
    partition_to_gaps,
    record_tree_size,
    record_versions,
    record_xver_profiles,
    reset_versions,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs


logger = logging.getLogger(__name__)

# Documents shorter than this (in tokens) skip content_index registration in
# the DAG tree's writing_through MISS path — see dag_overhead_mitigation.
# 0 = always index (current behavior), so this is opt-in.
SGLANG_DAG_MIN_INDEX_LEN = int(os.environ.get("SGLANG_DAG_MIN_INDEX_LEN", "0"))

# Real eviction-event counter, for comparing SGLang's actual cache-eviction
# behavior against vLLM's BlockPool under identical concurrent load (see the
# narrativeqa cached_tokens investigation -- ruled out KV-pool capacity as
# the cause, both engines report ~40K usable tokens; this checks whether
# eviction POLICY/aggressiveness explains the gap instead). Off by default,
# zero cost when unset. One print per real eviction call (mirrors this
# file's existing [SPLICE-UNLOCK]-style debug prints) -- grep+sum
# num_evicted across a run for the real total, same as vLLM's planned
# BlockPool-side counterpart.
SGLANG_RADIX_EVICT_LOG = os.environ.get("SGLANG_RADIX_EVICT_LOG", "0") not in ("0", "", "false")

# Diagnostic: SGLANG_KV_DUMP_DIR=<dir> saves each finished benchmark request's
# prompt K/V (every SGLANG_KV_DUMP_LAYER_STRIDE-th layer plus the last,
# fp16 on CPU) to <dir>/<rid>.pt, so a spliced run can be compared token by
# token with a full-recompute run of the same prompt. Only rids shaped like
# benchmark_eval.py's "<arm>-<qi>" are dumped (skips pre-warm requests).
SGLANG_KV_DUMP_DIR = os.environ.get("SGLANG_KV_DUMP_DIR")
SGLANG_KV_DUMP_LAYER_STRIDE = int(os.environ.get("SGLANG_KV_DUMP_LAYER_STRIDE", "8"))


def _dump_prompt_kv(req, kv_indices, kv_cache):
    import re
    rid = str(getattr(req, "rid", ""))
    if not re.fullmatch(r"[a-g]-\d+", rid):
        return
    n_prompt = min(len(req.origin_input_ids), kv_indices.numel())
    slots = kv_indices[:n_prompt].to(kv_cache.get_key_buffer(0).device)
    num_layers = getattr(kv_cache, "layer_num", None) or kv_cache.num_layers
    layers = sorted(set(range(0, num_layers, SGLANG_KV_DUMP_LAYER_STRIDE)) | {num_layers - 1})
    k = torch.stack([kv_cache.get_key_buffer(l)[slots] for l in layers]).half().cpu()
    v = torch.stack([kv_cache.get_value_buffer(l)[slots] for l in layers]).half().cpu()
    os.makedirs(SGLANG_KV_DUMP_DIR, exist_ok=True)
    torch.save({"rid": rid, "layers": layers, "input_ids": list(req.origin_input_ids[:n_prompt]),
                "k": k, "v": v}, os.path.join(SGLANG_KV_DUMP_DIR, f"{rid}.pt"))

# Inserts never store a KV slot in a second node (tree_v2.cpp's
# writing_through). Slots the tree does not adopt stay the request's: kept
# while it runs, freed by cache_finished_req. Covers the merging insert too
# (the C++ side always took the flag from the env; this side used to require
# plain inserts, so merging-insert runs freed slots the tree still owned).
SGLANG_DAG_SAFE_INSERT = os.environ.get("SGLANG_DAG_SAFE_INSERT", "0") == "1"
# See schedule_batch.py's definition.
SGLANG_SPLICE_FOLD_ACCOUNTING_FIX = (
    os.environ.get("SGLANG_SPLICE_FOLD_ACCOUNTING_FIX", "0") == "1"
)
# Debug (needs SGLANG_DAG_SAFE_INSERT's slot-owner map): raise on any
# allocator free of a KV slot a tree node still owns -- a double free that
# would hand the node's KV to the next allocation. Off by default.
SGLANG_DEBUG_FREE_GUARD = os.environ.get("SGLANG_DEBUG_FREE_GUARD", "0") == "1"
# Debug: print free / tree-held / unaccounted KV slots as each request
# finishes (the unaccounted part must not grow in a one-at-a-time run).
SGLANG_DEBUG_SLOT_AUDIT = os.environ.get("SGLANG_DEBUG_SLOT_AUDIT", "0") == "1"
# See dag_splice.py / flashinfer_backend.py: DAG hops share donor KV in place.
SGLANG_DAG_INPLACE_SHARE = os.environ.get("SGLANG_DAG_INPLACE_SHARE", "0") == "1"
# Mirrors tree_v2_impl.h hang_borrowed_enabled(): a shared document can span
# several nodes after a request hangs its borrowed run into the tree.
SGLANG_DAG_HANG_BORROWED = os.environ.get("SGLANG_DAG_HANG_BORROWED", "0") == "1"
# SGLANG_SPLICE_STORE_OWN_COPY (2026-10-27, ablation baseline; needs
# SGLANG_DAG_INPLACE_SHARE): when a request finishes, copy every slot it
# borrowed in place past the plain trie prefix into fresh slots of its own, so
# the insert stores its whole prompt as its own radix path -- the
# "content hash + own copy" alternative to linking through multi-parent nodes.
# K carries no RoPE under in-place sharing, so a slot copy is position-correct.
SGLANG_SPLICE_STORE_OWN_COPY = os.environ.get("SGLANG_SPLICE_STORE_OWN_COPY", "0") == "1"
_HEAD_PROBE_DEBUG = os.environ.get("SGLANG_SPLICE_HEAD_PROBE_DEBUG", "0") == "1"


def _install_free_guard(allocator, tree):
    orig_free = allocator.free

    def guarded_free(free_index):
        if free_index is not None and free_index.numel() > 0:
            mask = tree.owned_slot_mask(free_index)
            if bool(mask.any()):
                bad = free_index.reshape(-1).cpu()[mask][:8].tolist()
                raise AssertionError(
                    f"[FREE-GUARD] freeing {int(mask.sum())} tree-owned KV slots "
                    f"(first: {bad}) of {free_index.numel()}")
        return orig_free(free_index)

    allocator.free = guarded_free


def _score_and_trim_dag_merge(key_tokens, first_dag, dag_len, node_hint, rid,
                               kv_cache=None, tree=None, recipient_slots=None,
                               d_repr_cache=None, donor_keys_cache=None):
    """Tail-only (n_back) view of _score_dag_merge_front_back."""
    return _score_dag_merge_front_back(
        key_tokens, first_dag, dag_len, node_hint, rid, kv_cache=kv_cache, tree=tree,
        recipient_slots=recipient_slots, d_repr_cache=d_repr_cache,
        donor_keys_cache=donor_keys_cache, front_trimmable=False)[1]


class _DonorReady(Exception):
    """_apply_head_probe: round 2 already has the donor slots from round 1."""


def _head_h_for(req, first_dag):
    """The head-probe deviation for the segment starting at first_dag (the
    shared rest after the probed head), or None."""
    hp = getattr(req, "head_probe", None) if req is not None else None
    if hp is not None and hp.get("h") is not None and hp.get("rest_q_off") == first_dag:
        return hp["h"]
    return None


def _score_dag_merge_front_back(key_tokens, first_dag, dag_len, node_hint, rid,
                                kv_cache=None, tree=None, recipient_slots=None,
                                d_repr_cache=None, donor_keys_cache=None,
                                front_trimmable=False, head_h=None):
    """Returns (n_front, n_back). n_front is always 0 unless front_trimmable
    (SGLANG_SPLICE_FRONT_REPAIR): the caller then gives back the whole
    segment and reuses its middle as a gap span -- see match_prefix.

    Same idea as dag_splice._score_and_trim, applied to the Phase-A
    (match_prefix's own tree_walk_dag) DAG-merged tail instead of a
    walk_plan/Phase-B REUSE run. front_trimmable is always False here for
    the same structural reason as the leading-edge fold: first_dag is the
    boundary where the recipient's own (real, trie-matched) prefix meets
    the donor content, so it can't be skip-then-resumed within one match --
    only the tail (furthest from the recipient's real context) can be given
    back to normal compute. Returns n_back (page-alignment is the caller's
    responsibility since page_size isn't available here without threading
    it through; RadixCacheCpp always has self.page_size).

    d_repr: recipient_slots (merged[:first_dag]) are trie-matched device
    indices -- a trie hit means those tokens' KV was already written by a
    real forward pass (this request's own history or another request's
    shared prefix), so it's available right now, same as Phase B's
    req.prefix_indices. Compared against the donor document's own opening
    K-vectors (tree.node_device_indices(node_hint)), same reasoning as
    dag_splice._score_and_trim. Falls back to d_struct-only (d_repr=0) when
    first_dag==0 (no real recipient context yet, e.g. the very first splice
    in a session) or kv_cache/tree aren't provided.

    d_repr_cache/donor_keys_cache: optional, caller-owned dicts (RadixCacheCpp
    passes its own self._d_repr_cache/self._donor_keys_cache; left as None by
    every existing test/call site here, preserving this function's original
    pure/uncached behavior exactly -- see test_radix_cache_cpp_dag_trim.py's
    test_real_kv_cache_gives_different_trim_than_constant_d, which calls this
    twice with the SAME (node_hint, first_dag, dag_len) but DIFFERENT kv_cache
    content and asserts DIFFERENT results, which a default-on cache would
    break). When provided: d_repr_cache short-circuits the whole GPU
    read+score+select+.item()-sync chain on a repeat (node_hint, dag_len,
    recipient_prefix) triple -- see RadixCacheCpp.__init__'s docstring on
    these caches for the safety argument (node_hint never recycled, full
    causal-prefix hash, value-snapshot copies unaffected by later eviction).
    donor_keys_cache helps even on a d_repr_cache MISS (different recipient
    prefix, same donor) by reusing the donor-side K-vector read alone.
    """
    # dag_len < SGLANG_SPLICE_MIN_REUSE (not just <= 0): Phase A's
    # tree_walk_dag has no min_reuse_len parameter the way Phase B's
    # walk_plan does (tree_v2_impl.h's "not profitable" gate), so without
    # this check every DAG-chained match -- even a 1-token one -- paid the
    # full GPU key-gather + score_splice + .cpu()-sync cost below. Measured
    # live (musique/Qwen3-8B, N=16): this function ran on all 33/33
    # match_prefix calls, ~1ms/call, ~76% of match_prefix's own wall time,
    # while only 13 of those matches were long enough to actually splice.
    if not SGLANG_SPLICE_DIVERGENCE_ENABLE:
        return 0, 0
    if dag_len < SGLANG_SPLICE_MIN_REUSE:
        # still a real splice (donor KV kept as-is), just too short to score
        if dag_len > 0 and node_hint is not None:
            _dump_jsonl(rid, node_hint, first_dag, dag_len, None, None, None,
                        "unscored_min_reuse", n_front_applied=0, n_back_applied=0,
                        path="dag")
        return 0, 0

    donor_prefix_tokens = []
    recipient_prefix_tokens = key_tokens[:first_dag]
    # Real ancestor-path tokens (tree_v2.cpp's ancestor_tokens; see
    # dag_splice._score_and_trim's docstring for the TODO(ancestor-walk-
    # binding) this closes) -- independent of the kv_cache/recipient_slots
    # guard below since d_struct doesn't need KV, only token ids.
    if tree is not None and node_hint is not None:
        try:
            donor_prefix_tokens = tree.ancestor_tokens(
                node_hint, divergence_mod.MAX_COMPARE_TOKENS)
        except (RuntimeError, IndexError):
            pass

    cache_key = None
    if d_repr_cache is not None and head_h is None:  # h is per request: no cache
        cache_key = (node_hint, dag_len, tuple(recipient_prefix_tokens), front_trimmable)
        cached = d_repr_cache.get(cache_key)
        if cached is not None:
            score, r, n_recompute, n_front, n_back = cached
            _dump_jsonl(rid, node_hint, first_dag, dag_len, score, r, n_recompute,
                        "cached", n_front_applied=n_front, n_back_applied=n_back, path="dag")
            return n_front, n_back

    donor_suffix_keys = None
    recipient_suffix_keys = None
    donor_chunk_keys = None
    donor_evicted = False
    if kv_cache is not None and tree is not None and node_hint is not None and recipient_slots is not None:
        try:
            num_layers = getattr(kv_cache, "layer_num", None) or kv_cache.num_layers
            probe_layer = divergence_mod.resolve_probe_layer(num_layers)
            probe_n = min(divergence_mod.MAX_REPR_TOKENS, recipient_slots.numel())
            if probe_n > 0:
                k_buf = kv_cache.get_key_buffer(probe_layer)
                recipient_suffix_keys = k_buf[recipient_slots[-probe_n:].long()]
                donor_suffix_key = (node_hint, "suffix", probe_n)
                donor_suffix_keys = (
                    donor_keys_cache.get(donor_suffix_key) if donor_keys_cache is not None else None
                )
                if donor_suffix_keys is None:
                    donor_slots = tree.node_device_indices(node_hint)[:probe_n].long()
                    donor_suffix_keys = k_buf[donor_slots]
                    if donor_keys_cache is not None:
                        donor_keys_cache[donor_suffix_key] = donor_suffix_keys
            # The merged span's own K-vectors (only used by content-aware
            # selectors like FrequencySelector, unlike donor_suffix_keys
            # above which is always the donor's opening-tokens reference for
            # d_repr) -- the common single-segment case has this span start
            # at node_hint's own offset 0 (q_off==ins_off, see match_prefix).
            chunk_n = min(dag_len, divergence_mod.MAX_REPR_TOKENS)
            if chunk_n > 0:
                donor_chunk_key = (node_hint, "chunk", chunk_n)
                donor_chunk_keys = (
                    donor_keys_cache.get(donor_chunk_key) if donor_keys_cache is not None else None
                )
                if donor_chunk_keys is None:
                    chunk_slots = tree.node_device_indices(node_hint)[:chunk_n].long()
                    if chunk_slots.numel() == chunk_n:
                        donor_chunk_keys = k_buf[chunk_slots]
                        if donor_keys_cache is not None:
                            donor_keys_cache[donor_chunk_key] = donor_chunk_keys
        except (RuntimeError, IndexError):
            donor_evicted = True

    score = divergence_mod.score_splice(
        donor_prefix_tokens, recipient_prefix_tokens,
        donor_suffix_keys=donor_suffix_keys,
        recipient_suffix_keys=recipient_suffix_keys,
        donor_evicted=donor_evicted,
        n_chunk=dag_len,
    )
    if head_h is not None:
        # SGLANG_SPLICE_HEAD_PROBE without interior repair: the measured head
        # deviation sets arm D's end-trim budget (d_struct/d_repr kept in the dump)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr,
                                               head_probe_d(head_h), score.lca_len,
                                               score.d_repr_skipped_evicted)
    jac = None
    if SGLANG_SPLICE_CTX_JACCARD and head_h is None:
        # context overlap sets the end-trim budget (dag_splice.ctx_jaccard)
        jac = ctx_jaccard(donor_prefix_tokens, recipient_prefix_tokens)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jaccard_d(jac),
                                               score.lca_len, score.d_repr_skipped_evicted)
    extra = ({"head_h": round(head_h, 5)} if head_h is not None
             else {"ctx_jaccard": round(jac, 5)} if jac is not None else None)
    if SGLANG_SPLICE_JUNCTION or SGLANG_SPLICE_JUNCTION_SCORE:
        jd = junction_distance(tree, kv_cache, node_hint, recipient_slots)
        if jd is not None:
            extra = {**(extra or {}), "junction_d": round(jd[0], 5),
                     "junction_pool_d": round(jd[1], 5)}
            if SGLANG_SPLICE_JUNCTION_SCORE and head_h is None:
                score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jd[0],
                                                       score.lca_len, score.d_repr_skipped_evicted)
    r, n_recompute = divergence_mod.recompute_budget(score.d, dag_len, rid=rid, node_id=node_hint)
    if SGLANG_SPLICE_REPAIR_EVERY_SPLICE:
        n_recompute = max(n_recompute, 1)
    if n_recompute <= 0:
        if cache_key is not None:
            d_repr_cache[cache_key] = (score, r, n_recompute, 0, 0)
        if extra is not None:
            _dump_jsonl(rid, node_hint, first_dag, dag_len, score, r, n_recompute,
                        "head_probe" if head_h is not None else "ctx_jaccard",
                        n_front_applied=0, n_back_applied=0, path="dag", extra=extra)
        return 0, 0

    if SGLANG_SPLICE_PROFILE_SELECT:  # dag_splice.profile_split: the whole budget, profile-placed
        n_front, n_back, sel = profile_split(key_tokens[first_dag:first_dag + dag_len],
                                             n_recompute, front_trimmable)
        if SGLANG_SPLICE_REPAIR_EVERY_SPLICE and n_front + n_back == 0:
            n_back = min(n_recompute, dag_len)
        _dump_jsonl(rid, node_hint, first_dag, dag_len, score, r, n_recompute, sel,
                    n_front_applied=n_front, n_back_applied=n_back, path="dag", extra=extra)
        if cache_key is not None:
            d_repr_cache[cache_key] = (score, r, n_recompute, n_front, n_back)
        return n_front, n_back

    meta = divergence_mod.SpliceChunkMeta(n_chunk=dag_len, donor_id=node_hint, recipient_id=rid,
                                           donor_chunk_keys=donor_chunk_keys)
    selector = divergence_mod.resolve_selector()
    idx = selector.select(meta, n_recompute).tolist()
    if not idx and not SGLANG_SPLICE_REPAIR_EVERY_SPLICE:
        if cache_key is not None:
            d_repr_cache[cache_key] = (score, r, n_recompute, 0, 0)
        return 0, 0

    # leading contiguous run [0, n_front) -- only when front_trimmable --
    # then the trailing contiguous run ending at dag_len-1 among the rest.
    n_front = 0
    if front_trimmable:
        while n_front < len(idx) and idx[n_front] == n_front:
            n_front += 1
    n_back = 0
    for i in range(len(idx) - 1, n_front - 1, -1):
        if idx[i] == dag_len - 1 - n_back:
            n_back += 1
        else:
            break
    if SGLANG_SPLICE_REPAIR_EVERY_SPLICE and n_front + n_back == 0:
        n_back = min(n_recompute, dag_len)

    # n_back here is pre-page-alignment (the caller in match_prefix does the
    # final page-floor rounding), but it's still the real post-selector
    # applied count, unlike n_recompute above -- see _dump_jsonl docstring.
    _dump_jsonl(rid, node_hint, first_dag, dag_len, score, r, n_recompute,
                type(selector).__name__, n_front_applied=n_front, n_back_applied=n_back,
                path="dag", extra=extra)
    if cache_key is not None:
        d_repr_cache[cache_key] = (score, r, n_recompute, n_front, n_back)
    return n_front, n_back

def _partition_to_dag_n_back(partition, first_dag, dag_len):
    """Convert a dag_splice._score_and_partition() result into the trailing
    n_back count match_prefix's existing trim-application code expects
    (prefix_len -= n_back; merged = merged[:prefix_len]): the distance from
    dag_len's own end back to the first RECOMPUTE island's start, or 0 if the
    partition is a single KEEP island (scatter disabled, zero budget, or the
    selector picked nothing -- see _score_and_partition's own short-circuits).

    Standalone/pure so it's unit-testable without the C++ tree match_prefix
    itself needs -- mirrors _score_and_trim_dag_merge's own testability.
    """
    for kind, abs_off, _length in partition:
        if kind == "RECOMPUTE":
            return dag_len - (abs_off - first_dag)
    return 0


import torch
# --- MOVE OUTSIDE THE CLASS AS A UTILITY FUNCTION ---
def CSPR_longest_contiguous_run(matches, block_size, min_start_pos):
    """
    matches: list of objects with .query_offset, .length, .device_indices
            (from RadixTree.match_infix), sorted by query_offset.
    Returns (start_pos, run_blocks) for the longest run of back-to-back blocks
    whose query_offset >= min_start_pos. run_blocks is the list of matches.
    """
    if not matches:
        return None, []
    ms = sorted(matches, key=lambda m: m.query_offset)
    best_start, best_run = None, []
    cur_run = []
    for m in ms:
        if m.query_offset < min_start_pos:
            continue
        if not cur_run:
            cur_run = [m]
        else:
            prev = cur_run[-1]
            # contiguous iff this block starts exactly where the last ended
            if m.query_offset == prev.query_offset + prev.length:
                cur_run.append(m)
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [m]
    if len(cur_run) > len(best_run):
        best_run = cur_run
    if not best_run:
        return None, []
    return best_run[0].query_offset, best_run
# ============================================================================
    # Infix gather sketch  —  prefill-skip prototype for TTFT measurement
    # ----------------------------------------------------------------------------
    # Goal: turn "match_infix found N reusable tokens" into "we did not prefill
    #        those N tokens", so you can MEASURE a TTFT gain.
    #
    # WHERE: add to RadixCacheCpp in radix_cache_cpp.py, called from
    #        cache_unfinished_req (or match_prefix) AFTER the normal prefix match.
    #
    # WHAT IT DOES (measurement-grade, not yet correctness-grade):
    #   1. Ask the C++ tree for infix matches (query_offset, length, kv indices).
    #   2. Keep only the LONGEST CONTIGUOUS run of matched blocks that starts at
    #      or after the normal prefix end — a contiguous run is what the extend
    #      kernel can skip without scatter support.
    #   3. Write those cached KV slot indices into req_to_token at their positions.
    #   4. Free the freshly-allocated duplicate slots for that run.
    #   5. Return the run length so the scheduler can shorten extend_num_tokens.
    #
    # HONESTY CAVEATS (must be stated in the paper):
    #   * RoPE positions of the reused block are NOT shifted here, and HKVD
    #     recompute is NOT applied — so the GENERATED OUTPUT of this prototype is
    #     numerically wrong. This path measures the SPEED CEILING only.
    #   * Pair the TTFT numbers from this with the SEPARATE offline quality curve
    #     (Step 6) under the matching recompute budget for the honest net result.
    #   * Only a single contiguous run is skipped (not every scattered infix), so
    #     the measured gain is a LOWER BOUND on the full design's potential.
    # ============================================================================
 
    def _longest_contiguous_run(matches, block_size, min_start_pos):
        """
        matches: list of objects with .query_offset, .length, .device_indices
                (from RadixTree.match_infix), sorted by query_offset.
        Returns (start_pos, run_blocks) for the longest run of back-to-back blocks
        whose query_offset >= min_start_pos. run_blocks is the list of matches.
        """
        if not matches:
            return None, []
        ms = sorted(matches, key=lambda m: m.query_offset)
        best_start, best_run = None, []
        cur_run = []
        for m in ms:
            if m.query_offset < min_start_pos:
                continue
            if not cur_run:
                cur_run = [m]
            else:
                prev = cur_run[-1]
                # contiguous iff this block starts exactly where the last ended
                if m.query_offset == prev.query_offset + prev.length:
                    cur_run.append(m)
                else:
                    if len(cur_run) > len(best_run):
                        best_run = cur_run
                    cur_run = [m]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        if not best_run:
            return None, []
        return best_run[0].query_offset, best_run    
class RadixCacheCpp(BasePrefixCache):
    def __init__(
        self,
        params: CacheInitParams,
        server_args: ServerArgs,
        enable_write_cancel: bool = False,
    ):
        self.disable = params.disable
        self.enable_write_cancel = enable_write_cancel

        assert (
            params.enable_kv_cache_events is False
        ), "HiRadixCache does not support kv cache events yet"
        
        self.hkvd_selection_by_node = {}

        # Memoizes _score_and_trim_dag_merge's GPU-dependent work across
        # match_prefix calls, to cut the .cpu()/sync cost documented in
        # divergence.py's compute_d_repr (~0.09-0.2ms/splice) that otherwise
        # fires on EVERY prefix match (Phase A runs unconditionally, see
        # DESIGN_NEW.md) -- suspected contributor to cases where TTFT is
        # faster than a baseline but E2E latency isn't, since it's paid
        # regardless of how much reuse a splice actually returns.
        #
        # _d_repr_cache: keyed by (node_hint, dag_len, recipient_prefix_
        # tokens-as-tuple) -> the final n_back. node_hint (an int NodeHandle,
        # see cpp_radix_tree/tree_v2.cpp's monotonic m_node_counter) is never
        # recycled across eviction, so it's a safe permanent donor identity.
        # dag_len is included because the same donor node can legitimately
        # match a shorter span for a request whose prompt only contains a
        # prefix of that node's content. The recipient prefix is hashed in
        # FULL (not just the probe window) because attention integrates the
        # whole causal history, not just the last few tokens -- two prefixes
        # sharing a tail but differing earlier can still produce different
        # K-vectors at the same positions.
        #
        # _donor_keys_cache: keyed by (node_hint, probe_n) -> the donor's own
        # K-vector read, independent of recipient content -- helps even on a
        # _d_repr_cache MISS (different recipient prefix hitting the same
        # donor), since donor content is immutable once written and
        # tree.node_device_indices/get_key_buffer's fancy-indexing read
        # always copies (a value snapshot, not a view tied to physical
        # memory that eviction could invalidate).
        self._d_repr_cache: dict = {}
        self._donor_keys_cache: dict = {}

        # record the nodes with ongoing write through
        self.ongoing_write_through: Set[IOHandle] = set()
        # record the node segments with ongoing load back
        self.ongoing_load_back: Set[IOHandle] = set()
        # todo: dynamically adjust the threshold
        self.write_through_threshold = (
            1 if server_args.hicache_write_policy == "write_through" else 2
        )
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.device = self.token_to_kv_pool_allocator.device
        self.req_to_token_pool = params.req_to_token_pool
        self.page_size = params.page_size
        self.kv_cache = self.token_to_kv_pool_allocator.get_kvcache()

        self.tp_group = params.tp_cache_group

        if params.enable_metrics:
            self.init_metrics_collector()

        if not server_args.enable_hierarchical_cache:
            self.tree = RadixTreeCpp(
                disabled=self.disable,
                page_size=self.page_size,
                host_size=None,  # no host cache, this should be removed in the future
                write_through_threshold=self.write_through_threshold,
                min_index_block_run=SGLANG_DAG_MIN_INDEX_LEN,
            )
            # Bucketed dynamic NTK: one key space per NTK bucket (the C++ tree
            # dedups by token ids and ignores extra_key); bucket_namespace.py
            from sglang.srt.layers.rotary_embedding.rope_spec import get_model_rope_spec, ntk_buckets
            if ntk_buckets(get_model_rope_spec()) is not None:
                from sglang.srt.mem_cache.bucket_namespace import BucketNamespacedTree
                self.tree = BucketNamespacedTree(self.tree)
            self.cache_controller = None
            if SGLANG_SPLICE_CONTENT_INDEX_ONLY or SGLANG_SPLICE_PLAIN_INSERT:
                self.tree.set_plain_insert(True)
            if SGLANG_DEBUG_FREE_GUARD and SGLANG_DAG_SAFE_INSERT:
                _install_free_guard(self.token_to_kv_pool_allocator, self.tree)
            if _TAG_DEBUG:
                from sglang.srt.mem_cache import dag_splice as _ds
                _ds._DONOR_TAG_FN = lambda nid, t=self.tree: t.node_tag(int(nid)) - 1
            if divergence_mod.TRACK_CREATORS:
                # provenance / exact-context: node -> creator id of the request
                # that created it (divergence._CREATORS)
                divergence_mod._NODE_TAG_FN = lambda nid, t=self.tree: t.node_tag(int(nid))
            return  # early return if hicache is not used

        raise NotImplementedError("Host cache is not supported yet")
    


    

    def CSPRtry_infix_skip(self, req, token_ids, kv_indices, normal_prefix_len, tau=0.30):
        """
        Calculates the Causal Pivot position based on tau,
        freezes the early part of the infix block, and passes the remaining suffix
        back to the prefill execution stream.
        """
        # 1. Ask the tree for infix matches (read-only).
        matches, reused_tokens = self.tree.match_infix(token_ids)
        if reused_tokens == 0:
            return 0

        # 2. Extract the longest contiguous run starting at/after the normal prefix end.
        start_pos, run = _longest_contiguous_run(
            matches, self.page_size, min_start_pos=normal_prefix_len
        )
        if not run:
            return 0

        total_infix_len = sum(m.length for m in run)
        
        # ─── CPSR PIECE-WISE BOUNDARY SPLIT ───────────────────────────────────
        frozen_len = int(total_infix_len * tau)
        
        # Page alignment check to prevent structural paging corruption in SGLang
        frozen_len = (frozen_len // self.page_size) * self.page_size
        
        if frozen_len == 0:
            logger.info(f"[CPSR] tau={tau} placed pivot at start. Recomputing entire infix block.")
            return 0
            
        end_frozen_pos = start_pos + frozen_len
        # ──────────────────────────────────────────────────────────────────────

        # 3. Point req_to_token at the cached slots *ONLY* for the Frozen Zone
        current_pos = start_pos
        tokens_skipped = 0
        
        for m in run:
            if m.query_offset < end_frozen_pos:
                block_frozen_len = min(m.length, end_frozen_pos - m.query_offset)
                
                cached_slots = m.device_indices[:block_frozen_len].to(self.device, dtype=torch.int64)
                
                # Directly bind the token mapping tables without slicing the stream engine tracking variables
                self.req_to_token_pool.req_to_token[
                    req.req_pool_idx, m.query_offset : m.query_offset + block_frozen_len
                ] = cached_slots
                
                tokens_skipped += block_frozen_len

        # 4. Free *ONLY* the duplicate freshly-allocated slots we just shadowed
        self.token_to_kv_pool_allocator.free(kv_indices[start_pos : end_frozen_pos])

        logger_msg = (
            f"[CPSR-Infix Skip] req={req.req_pool_idx} | Total Infix Block: {total_infix_len} tokens | "
            f"FROZEN (Skipped Prefill): {tokens_skipped} tokens (pos {start_pos}:{end_frozen_pos}) | "
            f"RECOMPUTED SUFFIX: {total_infix_len - tokens_skipped} tokens (pos {end_frozen_pos}:{start_pos + total_infix_len})"
        )
        logger.info(logger_msg)

        # 5. Save the tracking state onto the request object so our loops know about it
        req.cpsr_frozen_len = tokens_skipped

        # Return 0 here to keep scheduler shapes unified and prevent CUDA Graph tensor corruption
        #return 0
        return tokens_skipped
        
    def try_infix_skip(self, req, token_ids, kv_indices, normal_prefix_len):
            """
            Add to RadixCacheCpp. Returns the number of tokens skipped via infix reuse
            (0 if none). Call AFTER the normal prefix match, BEFORE prefill.

            self                : RadixCacheCpp
            req                 : the Req being scheduled
            token_ids           : full token id list for this request
            kv_indices          : freshly-allocated KV slot indices for this request
            normal_prefix_len   : tokens already covered by the ordinary prefix match
            """
            # 1. Ask the tree for infix matches (read-only).
            matches, reused_tokens = self.tree.match_infix(token_ids)
            if reused_tokens == 0:
                return 0

            # 2. Longest contiguous run starting at/after the normal prefix end.
            start_pos, run = _longest_contiguous_run(
                matches, self.page_size, min_start_pos=normal_prefix_len
            )
            if not run:
                return 0

            run_len = sum(m.length for m in run)
            end_pos = start_pos + run_len

            # 3. Point req_to_token at the cached slots for the run's positions.
            #    (device_indices of each match are the pool slots holding that block.)
            for m in run:
                delta = m.query_offset - m.cached_origin_offset   # new pos - old pos
                logger.info(f"[infix] block len={m.length} δ={delta}")
                cached = m.device_indices.to(self.device, dtype=torch.int64)
                self.req_to_token_pool.req_to_token[
                    req.req_pool_idx, m.query_offset : m.query_offset + m.length
                ] = cached

            # 4. Free the duplicate freshly-allocated slots we just shadowed.
            self.token_to_kv_pool_allocator.free(kv_indices[start_pos:end_pos])

            # 5. Tell the caller how many tokens can be removed from the prefill.
            #    The scheduler must reduce extend_num_tokens by run_len for the win
            #    to show up as lower TTFT. (Requires the contiguous run to be at the
            #    tail of the to-prefill region for the simplest kernel path; otherwise
            #    you need the extend/mask change — the harder gather.)
            logger_msg = (
                f"[infix-skip] req={req.req_pool_idx} skipped {run_len} tokens "
                f"(pos {start_pos}:{end_pos}); total infix-reusable={reused_tokens}"
            )
            try:
                import logging
                logging.getLogger(__name__).info(logger_msg)
            except Exception:
                pass

            return run_len
    def _merge_tensor(self, l: List[torch.Tensor]) -> torch.Tensor:
        """
        Merge a list of tensors into a single tensor.
        Args:
            l (List[torch.Tensor]): List of tensors to merge.
        Returns:
            torch.Tensor: Merged tensor.
        """
        if len(l) == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        elif len(l) == 1:
            return l[0]
        else:
            return torch.cat(l)

    def reset(self):
        if self.cache_controller is not None:
            # need to clear the acks before resetting the cache controller
            raise NotImplementedError("Host cache is not supported yet")
        self.tree.reset()
        reset_versions()  # SGLANG_DAG_VERSIONS state refers to the old tree
        # tree.reset() restarts node ids at 1 (tree_v2_impl.h), so these
        # node-id-keyed caches would otherwise hand a new document the scores
        # / K-vectors of whatever flushed node used to have its id.
        self._d_repr_cache.clear()
        self._donor_keys_cache.clear()
        self.hkvd_selection_by_node.clear()
    def _choose_dag_version(self, req, dag_segments, merged, prefix_len):
        """SGLANG_DAG_VERSIONS with in-place sharing: the walk shared the last
        DAG segment's donor in place; choose which cached version of that
        document the request shares instead (dag_splice._pick_version). K is
        stored without RoPE here, so any version's slots are valid at this
        offset as they are: a better version is swapped in by slot, no copy.
        No version close enough: the match ends where the document starts and
        the request computes it (stored as a new version at finish). The
        divergence-guided repair below then scores whatever segment remains.
        Returns the new (dag_segments, merged, prefix_len)."""
        if str(req.rid).startswith(VERSION_BUILD_RID_PREFIX):
            # a background build must compute everything past its own cached
            # pieces: share no donor at all, not even an earlier chained one
            q_off = int(dag_segments[0].query_offset)
            return [], merged[:q_off], q_off
        seg = dag_segments[-1]
        q_off = int(seg.query_offset)
        length = prefix_len - q_off
        node = int(seg.node)
        node_off = int(seg.insert_offset) - int(self.tree.node_insert_offset(node))
        page_size = getattr(self, "page_size", 1) or 1
        if length < SGLANG_SPLICE_MIN_REUSE or node_off < 0:
            return dag_segments, merged, prefix_len
        picked = _pick_version(req, self.tree, self.kv_cache, node, node_off, q_off, length,
                               page_size, ref_slots=merged[:q_off])
        if picked is None:
            return list(dag_segments[:-1]), merged[:q_off], q_off
        nid, off, n = picked
        if (nid, off) == (node, node_off) and n >= length:
            return dag_segments, merged, prefix_len
        slots = self.tree.node_device_indices(nid)[off:off + n].to(merged.device,
                                                                     dtype=merged.dtype)
        new_seg = SimpleNamespace(query_offset=q_off, length=n, node=nid,
                                  insert_offset=int(self.tree.node_insert_offset(nid)) + off)
        return list(dag_segments[:-1]) + [new_seg], torch.cat([merged[:q_off], slots]), q_off + n

    def _apply_head_probe(self, req, dag_segments, merged, prefix_len):  # noqa: C901
        """SGLANG_SPLICE_HEAD_PROBE: two-round prefill for a document the walk
        shares in place (the last DAG segment). Round 1: the match ends where
        the document starts and the scheduler caps the prefill at its first
        SGLANG_SPLICE_HEAD_PROBE_TOKENS tokens (req.head_probe_cap,
        schedule_policy.py), so the request computes its own head. Round 2
        (the head is in the request's rows): h = the head's deviation from the
        cached copy's head (dag_splice.head_probe_deviation), and the match is
        rebuilt as the request's own rows up to the end of the head followed by
        the cached copy's remaining tokens, shared in place (K carries no RoPE
        here). The interior repair below then spends a budget r(h) on that
        rest (dag_splice._score_and_partition reads req.head_probe).
        Returns the new (dag_segments, merged, prefix_len)."""
        H = SGLANG_SPLICE_HEAD_PROBE_TOKENS
        hp = getattr(req, "head_probe", None)
        if hp is None:
            if not dag_segments:
                return dag_segments, merged, prefix_len
            seg = dag_segments[-1]
            q_off = int(seg.query_offset)
            length = prefix_len - q_off
            node = int(seg.node)
            node_off = int(seg.insert_offset) - int(self.tree.node_insert_offset(node))
            if length < H + SGLANG_SPLICE_MIN_REUSE or node_off < 0:
                return dag_segments, merged, prefix_len  # too short to probe
            hp = req.head_probe = {"q_off": q_off, "len": length, "node": node,
                                   "node_off": node_off, "head": H, "h": None}
            if SGLANG_DAG_HANG_BORROWED:
                # the cached copy's slots as this walk found them; round 2
                # cannot re-find them past the request's own (re-contexted) head
                hp["donor"] = merged[q_off:q_off + length].clone()
        if hp.get("gone"):
            return dag_segments, merged, prefix_len
        q_off, length, node, node_off = hp["q_off"], hp["len"], hp["node"], hp["node_off"]
        prefilled = int(getattr(req, "inplace_prefilled_len", 0) or 0)
        if _HEAD_PROBE_DEBUG:
            print(f"[HEAD-PROBE] rid={req.rid} q_off={q_off} len={length} node={node} "
                  f"node_off={node_off} pool={req.req_pool_idx} prefilled={prefilled} "
                  f"walk_prefix={prefix_len} segs={[(int(s.query_offset), int(s.length), int(s.node)) for s in dag_segments]} "
                  f"h={hp['h']}", flush=True)
        if req.req_pool_idx is None or prefilled < q_off + H:
            # round 1: stop at the document; the head is computed this round
            req.head_probe_cap = q_off + H
            keep = [s for s in dag_segments if int(s.query_offset) < q_off]
            n = min(prefix_len, q_off)
            return keep, merged[:n], n
        req.head_probe_cap = None
        row = self.req_to_token_pool.req_to_token[req.req_pool_idx]
        if prefilled > q_off + H:
            # round 1 was not cut at the head (another cap or the chunk size
            # won): those rows are this request's own fresh KV, keep them
            hp["gone"] = True
            if _HEAD_PROBE_DEBUG:
                print(f"[HEAD-PROBE-GONE] rid={req.rid} why=overshoot prefilled={prefilled} "
                      f"head_end={q_off + H}", flush=True)
            return [], row[:prefilled].to(merged.device, dtype=merged.dtype), prefilled
        try:
            if hp.get("donor") is not None:
                donor = hp["donor"].to(merged.device)
                own0, off0 = self.tree.slot_owner_of(int(donor[H]))
                if (not bool(self.tree.owned_slot_mask(donor.cpu()).all()) or own0 == 0
                        or self.tree.node_tokens(own0)[off0] != req.fill_ids[q_off + H]):
                    raise RuntimeError("cached copy changed")
                n_own = len(self.tree.node_tokens(own0))
                rest_seg = SimpleNamespace(
                    query_offset=q_off + H, length=min(length - H, n_own - off0), node=own0,
                    insert_offset=int(self.tree.node_insert_offset(own0)) + off0)
                raise _DonorReady()
            ntoks = self.tree.node_tokens(node)
            if ntoks[node_off:node_off + H] != req.fill_ids[q_off:q_off + H]:
                raise RuntimeError("cached copy changed")
            rest_seg = None
            if ntoks[node_off:node_off + length] == req.fill_ids[q_off:q_off + length]:
                donor = self.tree.node_device_indices(node)[node_off:node_off + length]
            elif SGLANG_DAG_HANG_BORROWED and prefix_len >= q_off + length:
                # the copy now spans several nodes (tree_v2.cpp hang): the
                # cached head is still this node's; the rest is the hop this
                # round's walk takes right after the head (the request's own
                # head, inserted in round 1, covers [q_off, q_off + H))
                rest_seg = next((s for s in dag_segments
                                 if int(s.query_offset) == q_off + H), None)
                if rest_seg is None:
                    raise RuntimeError("cached copy changed")
                donor = torch.cat([
                    self.tree.node_device_indices(node)[node_off:node_off + H].to(merged.device),
                    merged[q_off + H:q_off + length].to(merged.device)])
            else:
                raise RuntimeError("cached copy changed")
        except _DonorReady:
            pass
        except RuntimeError:
            hp["gone"] = True  # the copy was evicted/split: the request computes the rest
            if _HEAD_PROBE_DEBUG:
                print(f"[HEAD-PROBE-GONE] rid={req.rid} why=copy_changed node={node} "
                      f"walk_prefix={prefix_len} need={q_off + length} "
                      f"segs={[(int(s.query_offset), int(s.length), int(s.node)) for s in dag_segments]}",
                      flush=True)
            return [], row[:q_off + H].to(merged.device, dtype=merged.dtype), q_off + H
        if hp["h"] is None:
            hp["h"] = head_probe_deviation(self.kv_cache, row[q_off:q_off + H], donor[:H])
            if _HEAD_PROBE_DEBUG:
                from sglang.srt.mem_cache import divergence as _dv
                nl = getattr(self.kv_cache, "layer_num", None) or self.kv_cache.num_layers
                vb = self.kv_cache.get_value_buffer(_dv.resolve_probe_layer(nl))
                fr, dn = row[q_off:q_off + 4].long(), donor[:4].long()
                print(f"[HEAD-PROBE-V] rid={req.rid} fresh_slots={fr.tolist()} donor_slots={dn.tolist()} "
                      f"fresh_norm={vb[fr.to(vb.device)].float().norm(dim=-1).mean().item():.3f} "
                      f"donor_norm={vb[dn.to(vb.device)].float().norm(dim=-1).mean().item():.3f} "
                      f"node_ins={self.tree.node_insert_offset(node)} h={hp['h']:.4f}", flush=True)
                ctx_slots = torch.cat([t.reshape(-1) for t in
                                       self.tree.match_prefix(req.fill_ids[:q_off], True)[0]])
                print(f"[HEAD-PROBE-CTX] rid={req.rid} row_ctx={row[:q_off][-3:].tolist()} "
                      f"tree_ctx={ctx_slots[-3:].tolist()} n_tree_ctx={ctx_slots.numel()} "
                      f"row_head_tail={row[q_off + H - 3:q_off + H + 2].tolist()}", flush=True)
                _d = os.environ.get("SGLANG_SPLICE_HEAD_PROBE_DUMP_DIR")
                if _d:
                    os.makedirs(_d, exist_ok=True)
                    torch.save({"fresh": vb[row[:q_off + H].long().to(vb.device)].float().cpu(),
                                "donor": vb[donor[:H].long().to(vb.device)].float().cpu()},
                               os.path.join(_d, f"{req.rid}.pt"))
                hv, _, hn, _, hsegs = self.tree.match_prefix(req.fill_ids[:q_off + H], True)
                hs = torch.cat([t.reshape(-1) for t in hv])
                print(f"[HEAD-PROBE-TREE] rid={req.rid} tree_len={hs.numel()} "
                      f"tree_head={hs[q_off:q_off + 3].tolist()} row_head={row[q_off:q_off + 3].tolist()} "
                      f"same={bool((hs[q_off:q_off + H].cpu() == row[q_off:q_off + H].cpu()).all()) if hs.numel() >= q_off + H else None}",
                      flush=True)
        hp["rest_q_off"] = q_off + H
        if rest_seg is not None:
            # interior repair scores only within this node
            rest = SimpleNamespace(query_offset=q_off + H,
                                   length=min(length - H, int(rest_seg.length)),
                                   node=int(rest_seg.node),
                                   insert_offset=int(rest_seg.insert_offset))
        else:
            rest = SimpleNamespace(query_offset=q_off + H, length=length - H, node=node,
                                   insert_offset=int(self.tree.node_insert_offset(node)) + node_off + H)
        slots = torch.cat([row[:q_off + H].to(merged.device, dtype=merged.dtype),
                           donor[H:].to(merged.device, dtype=merged.dtype)])
        return [rest], slots, q_off + length

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        set_request_bucket(self.tree, params.req)  # bucketed dynamic NTK key space
        key = params.key
        # NO_REUSE_RID_PREFIX: match nothing, so the whole prompt is computed
        no_reuse = params.req is not None and str(params.req.rid).startswith(NO_REUSE_RID_PREFIX)
        if params.req is not None:
            params.req.phase_a_chain_planned = False  # set by _chain_repair_plan
        from sglang.srt.mem_cache.splice_timing import timed as _t
        with _t("mp.tree_match"):
          (device_indices_vec, host_indices_length,
           node_gpu, node_cpu, dag_segments) = (
            self.tree.match_prefix(
                key.token_ids[:0] if no_reuse else key.token_ids,
                SGLANG_SPLICE_DISABLE_DAG_MERGE or SGLANG_SPLICE_CONTENT_INDEX_ONLY,
            )
          )

        # Bucketed dynamic NTK (rope_spec): KV is exact only for readers of the
        # bucket it was computed in; cut the match at the first slot from
        # another bucket and walk again with that shorter key.
        if params.req is not None and device_indices_vec and not no_reuse:
            from sglang.srt.layers.rotary_embedding.rope_spec import bucket_match_len, ntk_buckets, get_model_rope_spec
            if ntk_buckets(get_model_rope_spec()) is not None:
                _all = torch.cat([t.reshape(-1) for t in device_indices_vec])
                _k = bucket_match_len(params.req, _all)
                _k -= _k % max(1, getattr(self, "page_size", 1) or 1)
                if _k < _all.numel():
                    (device_indices_vec, host_indices_length,
                     node_gpu, node_cpu, dag_segments) = self.tree.match_prefix(
                        key.token_ids[:_k],
                        SGLANG_SPLICE_DISABLE_DAG_MERGE or SGLANG_SPLICE_CONTENT_INDEX_ONLY)

        # contiguous coverage = trie hops + dag hops, in walk order
        prefix_len = sum(int(t.numel()) for t in device_indices_vec)
        if os.environ.get("SGLANG_DAG_WALK_DEBUG") == "1" and params.req is not None:
            print(f"[WALK-DBG] rid={params.req.rid} prefix_len={prefix_len} "
                  f"key_len={len(key.token_ids)} segs="
                  f"{[(int(s.query_offset), int(s.length)) for s in dag_segments]}",
                  file=sys.stderr, flush=True)

        # ── dag segments arrive as part of the WALK now: they are inside
        #    the contiguous match, but stored at a different position, so
        #    each one needs RoPE correction. Reuse the infix_spans tuple
        #    format so the fold/rotation machinery works unchanged. ──
        infix_spans = []
        for seg in dag_segments:
            q_off = int(seg.query_offset)
            ins_off = int(seg.insert_offset)
            length = int(seg.length)
            if q_off == ins_off:
                continue  # same position → no correction needed
            # indices for this segment are already inside device_indices_vec;
            # rotation only needs the slot ids, recover them by offset:
            infix_spans.append((q_off, ins_off, length, None, int(seg.node)))

        if infix_spans:
            """logger.info(f"[dag] {len(infix_spans)} merged segments in walk, "
                        f"prefix_len={prefix_len}")"""
            for (off, ins, length, _, node_id) in infix_spans:
                logger.info(f"[dag] q_off={off} ins_off={ins} "
                            f"len={length} node={node_id}")

        merged = self._merge_tensor(device_indices_vec)
        if (dag_segments and SGLANG_DAG_VERSIONS and SGLANG_DAG_INPLACE_SHARE
                and params.req is not None):
            dag_segments, merged, prefix_len = self._choose_dag_version(
                params.req, dag_segments, merged, prefix_len)
            infix_spans = [(int(s.query_offset), int(s.insert_offset), int(s.length), None,
                            int(s.node)) for s in dag_segments
                           if int(s.query_offset) != int(s.insert_offset)]
        if (_HEAD_PROBE_DEBUG and params.req is not None
                and re.fullmatch(r"[a-g]-\d+", str(params.req.rid))):
            _segs = [(int(s.query_offset), int(s.length), int(s.node),
                      int(s.insert_offset) - int(self.tree.node_insert_offset(int(s.node))))
                     for s in dag_segments]
            print(f"[HEAD-PROBE-MATCH] rid={params.req.rid} prefix={prefix_len} "
                  f"fill={len(params.req.fill_ids)} segs(q_off,len,node,node_off)={_segs} "
                  f"hp={getattr(params.req, 'head_probe', None)}", flush=True)
        if (SGLANG_SPLICE_HEAD_PROBE and SGLANG_DAG_INPLACE_SHARE and params.req is not None
                and (dag_segments or getattr(params.req, "head_probe", None) is not None)):
            dag_segments, merged, prefix_len = self._apply_head_probe(
                params.req, dag_segments, merged, prefix_len)
            infix_spans = [(int(s.query_offset), int(s.insert_offset), int(s.length), None,
                            int(s.node)) for s in dag_segments
                           if int(s.query_offset) != int(s.insert_offset)]
        if dag_segments:
            # agg_first_dag (first hop, aggregate across the whole chain) is
            # what MatchResult.dag_matched_len must report below: everything
            # from the first dag hop to the end is dag-touched and ineligible
            # for cache_unfinished_req's "pure trie refresh" fast path,
            # regardless of which segment we SCORE against -- keep this the
            # same aggregate definition cache_unfinished_req's own
            # recomputation uses, or the two disagree on how much of
            # req.prefix_indices is dag-inflated and corrupt the
            # old_prefix_len<=new_prefix_len invariant across chunked-prefill
            # rounds (hit live: AssertionError old=92 new=7 dag=118 ...).
            agg_first_dag = min(int(s.query_offset) for s in dag_segments)

            # Score/trim against the LAST chained segment, not the first:
            # tree_walk_dag can hop through several donor nodes in one walk
            # (doc1 -> doc2 -> doc3, each its own dag_children/content_index
            # merge), but front_trimmable=False means only the tail of the
            # WHOLE matched span can ever be given back to recompute -- so
            # the last segment is the only one whose tail is structurally
            # eligible for trimming. Using dag_segments[0] here (the old
            # behavior) scored EVERY chain against the first, smallest donor
            # (usually right after sys_text) regardless of how many further
            # segments followed, which pinned first_dag at a fixed, ~content-
            # free boundary and always used the wrong donor's KV for
            # d_repr/FrequencySelector. Using the last segment gives both a
            # real, per-request-varying recipient reference (merged[:first_dag]
            # now legitimately includes every earlier chained segment's real
            # KV) and the correct donor for whatever's actually in the
            # trimmable tail. This first_dag/dag_len pair is for SCORING only
            # -- NOT what gets stored as dag_matched_len (see agg_dag_len
            # below).
            last_seg = dag_segments[-1]
            first_dag = int(last_seg.query_offset)
            dag_len = prefix_len - first_dag   # last segment's own length
        else:
            agg_first_dag = prefix_len
            first_dag = prefix_len
            dag_len = 0
            last_seg = None

        # ── divergence-guided recompute: give back the tail of the DAG-
        #    merged span so the recipient's real forward pass recomputes it
        #    under its own context, instead of claiming the donor's KV as
        #    already-cached for the whole span. This is the SAME idea as
        #    dag_splice._score_and_trim, applied to Phase-A's own DAG merge
        #    (this walk's tree_walk_dag), which is a separate, currently-
        #    ungated mechanism from walk_plan's Phase-B REUSE runs -- see
        #    RAG-pivot session notes on why both paths need the hook. ──
        node_hint = int(last_seg.node) if last_seg is not None else None
        recipient_slots = merged[:first_dag] if first_dag > 0 else None
        page_size = getattr(self, "page_size", 1) or 1
        interior = (SGLANG_SPLICE_INTERIOR_REPAIR and SGLANG_SPLICE_DIVERGENCE_ENABLE
                    and params.req is not None and node_hint is not None
                    and dag_len >= SGLANG_SPLICE_MIN_REUSE)
        chain = (SGLANG_SPLICE_REPAIR_CHAIN and SGLANG_SPLICE_DIVERGENCE_ENABLE
                 and params.req is not None and len(dag_segments) > 1
                 and not SGLANG_SPLICE_SCATTER_ENABLE)
        if chain:
            # SGLANG_SPLICE_REPAIR_CHAIN: repair every chained segment (front,
            # tail or interior blocks, each by its own score), not just the last
            with _t("mp.chain_repair_plan"):
                keep_end, gaps = self._chain_repair_plan(
                    params.req, key, merged, prefix_len, dag_segments, agg_first_dag, page_size)
            params.req.front_repair_gaps = gaps or None
            params.req.phase_a_chain_planned = True
            first_dag = agg_first_dag
            dag_len = prefix_len - agg_first_dag
            n_back = prefix_len - keep_end
        elif interior:
            # SGLANG_SPLICE_INTERIOR_REPAIR: keep the segment's leading KEEP
            # run in the matched prefix, recompute the chosen blocks, and
            # reuse every later KEEP run as a gap span (consumed later this
            # same init_next_round_input, schedule_batch.py ->
            # dag_splice.materialize_front_repair_gaps).
            seg_node_off = (int(last_seg.insert_offset)
                            - int(self.tree.node_insert_offset(node_hint)))
            partition = _score_and_partition(
                params.req, self.tree, self.kv_cache, node_hint, first_dag,
                dag_len, page_size, node_off=seg_node_off,
                recipient_prefix_tokens=key.token_ids[:first_dag],
                recipient_slots=merged[:first_dag], interior=True,
            )
            lead, gaps = partition_to_gaps(partition, node_hint, seg_node_off, first_dag)
            params.req.front_repair_gaps = gaps or None
            n_back = dag_len - lead
        elif SGLANG_SPLICE_SCATTER_ENABLE:
            # Scatter path (Milestone 2): reuse dag_splice._score_and_partition
            # (built and tested for Phase B) applied to this same last-chained
            # segment, instead of _score_and_trim_dag_merge's trailing-only
            # back-trim below. node_off=0 matches the pre-existing
            # approximation _score_and_trim_dag_merge already makes ("the
            # common single-segment case has this span start at node_hint's
            # own offset 0") -- not something this pass changes. Truncate at
            # the first RECOMPUTE island's start (not just a trailing run) so
            # an interior "hot" region inside the donor segment can be given
            # back, not just its tail. Preserves the exact old behavior when
            # disabled: _score_and_partition itself returns a single KEEP
            # island when SGLANG_SPLICE_SCATTER_ENABLE is off, but we only
            # reach this branch when it's on, so arms not opting into scatter
            # (c/d) never even call this path -- see the else branch below.
            n_back = 0
            if node_hint is not None and dag_len > 0:
                # recipient_prefix_tokens/recipient_slots overrides: mirror
                # _score_and_trim_dag_merge's own reference exactly
                # (key.token_ids[:first_dag] / merged[:first_dag], both from
                # THIS round's fresh match) instead of _score_and_partition's
                # default (req.fill_ids/req.prefix_indices), which can be
                # stale here -- req.prefix_indices isn't updated with this
                # round's match result until after match_prefix returns, and
                # stays intentionally frozen across rounds for an
                # already-dag-touched request (cache_unfinished_req).
                # Always pass a real (possibly empty, when first_dag==0)
                # tensor -- an empty slice makes _score_and_partition's own
                # probe_n==0 short-circuit fire (same "no real recipient
                # context yet" fallback _score_and_trim_dag_merge has for
                # first_dag==0), rather than falling back to its req.prefix_
                # indices default, which None would trigger.
                partition = _score_and_partition(
                    params.req, self.tree, self.kv_cache, node_hint, first_dag,
                    dag_len, page_size, node_off=0,
                    recipient_prefix_tokens=key.token_ids[:first_dag],
                    recipient_slots=merged[:first_dag],
                )
                n_back = _partition_to_dag_n_back(partition, first_dag, dag_len)
                """print(f"[DAG-SCATTER] rid={getattr(params.req, 'rid', '?')[:8]} "
                      f"node={node_hint} first_dag={first_dag} dag_len={dag_len} "
                      f"n_islands={len(partition)} n_back={n_back}", flush=True)"""
        else:
            n_front, n_back = _score_dag_merge_front_back(
                key.token_ids, first_dag, dag_len, node_hint,
                getattr(params.req, "rid", None),
                kv_cache=self.kv_cache, tree=self.tree, recipient_slots=recipient_slots,
                d_repr_cache=self._d_repr_cache, donor_keys_cache=self._donor_keys_cache,
                front_trimmable=SGLANG_SPLICE_FRONT_REPAIR and params.req is not None,
                head_h=_head_h_for(params.req, first_dag),
            )
            if n_front:
                # The match must stay a contiguous prefix, so the front band
                # can't be skipped inside it: give the whole last segment
                # back (prefix ends at first_dag) and reuse its middle as a
                # gap span, consumed later this same init_next_round_input
                # (schedule_batch.py -> dag_splice.materialize_front_repair_gaps).
                n_front = -(-n_front // page_size) * page_size
                n_back_pg = (n_back // page_size) * page_size
                keep_len = dag_len - n_front - n_back_pg
                if keep_len > 0:
                    seg_node_off = (int(last_seg.insert_offset)
                                    - int(self.tree.node_insert_offset(node_hint)))
                    params.req.front_repair_gaps = [(
                        first_dag + n_front, keep_len, node_hint, seg_node_off + n_front)]
                n_back = dag_len
        if n_back:
            n_back = min(n_back, dag_len)
            n_back = (n_back // page_size) * page_size
        if n_back:
            prefix_len -= n_back
            merged = merged[:prefix_len]
            dag_len -= n_back
        # aggregate dag-inflated length for bookkeeping, after the same trim
        # applied to prefix_len above -- see agg_first_dag comment.
        agg_dag_len = (prefix_len - agg_first_dag) if dag_segments else 0

        # fill in the slot tensor for each dag span from the (possibly
        # trimmed) merged indices; drop/cap any segment past the new end.
        capped_spans = []
        for (off, ins, length, _, node_id) in infix_spans:
            length = max(0, min(length, prefix_len - off))
            if length <= 0:
                continue
            capped_spans.append((off, ins, length, merged[off: off + length], node_id))
        infix_spans = capped_spans

        """logger.info(f"[dag-wrap] segs={len(dag_segments)} dag_len={dag_len} "
                    f"trimmed_back={n_back}")"""
        # ── lock every merged node the walk still actually uses after
        #    trimming (its own [q_off, q_off+length) still overlaps the
        #    retained [0, prefix_len) span -- independent of whether it
        #    needed rotation/infix_spans, since q_off==ins_off segments
        #    never appear there but still contribute real KV to `merged`);
        #    these are NOT on last_node's ancestry (its m_parent chain
        #    belongs to the donor's path), so ancestry locking alone
        #    leaves them evictable ──
        dag_locked = []
        _seen = set()
        for seg in dag_segments:
            if int(seg.query_offset) >= prefix_len:
                continue  # entirely trimmed away
            nid = int(seg.node)
            if nid not in _seen:
                self.tree.lock_ref(nid, True)
                dag_locked.append(nid)
                _seen.add(nid)
        # Only the last chained segment is scored/trimmed above (unless
        # SGLANG_SPLICE_REPAIR_CHAIN scored them all); the earlier ones keep
        # donor KV with no repair. Dump them too so a request's dump-record
        # count reflects every splice it really has.
        if SGLANG_SPLICE_DIVERGENCE_ENABLE and not chain:
            rid = getattr(params.req, "rid", None)
            for seg in dag_segments[:-1]:
                q_off = int(seg.query_offset)
                seg_len = min(int(seg.length), prefix_len - q_off)
                if seg_len <= 0:
                    continue
                _dump_jsonl(rid, int(seg.node), q_off, seg_len, None, None, None,
                            "unscored_chain", n_front_applied=0, n_back_applied=0,
                            path="dag")
        result = MatchResult(
            device_indices=merged,
            last_device_node=node_gpu,
            last_host_node=node_cpu,
            best_match_node=node_cpu,
            host_hit_length=host_indices_length,
            infix_spans=tuple(infix_spans),
            dag_matched_len=agg_dag_len,
            dag_locked_nodes=tuple(dag_locked),
        )
        return result
    
    def _chain_repair_plan(self, req, key, merged, prefix_len, dag_segments,
                           agg_first_dag, page_size):
        """SGLANG_SPLICE_REPAIR_CHAIN: score and repair every chained Phase A
        segment with the active repair position -- interior blocks
        (SGLANG_SPLICE_INTERIOR_REPAIR), the opening (SGLANG_SPLICE_FRONT_REPAIR)
        or the tail -- each with its own budget. Returns (keep_end, gaps): the
        match keeps [0, keep_end) (the reused runs contiguous with the first
        segment's start), and every later reused run is a (q_off, length,
        node_id, node_off) gap for materialize_front_repair_gaps. A run that
        touches the previous one gets one page recomputed at the seam, since a
        gap starting where the previous one ends would be skipped."""
        rid = getattr(req, "rid", None)
        keeps = []
        segs = [(int(s.query_offset), int(s.length), int(s.node), int(s.insert_offset))
                for s in dag_segments]
        if SGLANG_SPLICE_CHAIN_TRIE:
            segs = self._with_trie_stretches(segs, merged, prefix_len)
        for i, (seg_q, seg_length, node, seg_ins) in enumerate(segs):
            seg_end = segs[i + 1][0] if i + 1 < len(segs) else prefix_len
            seg_len = min(seg_length, seg_end - seg_q)
            if seg_len <= 0:
                continue
            node_off = seg_ins - int(self.tree.node_insert_offset(node))
            if SGLANG_SPLICE_INTERIOR_REPAIR and seg_len >= SGLANG_SPLICE_MIN_REUSE:
                partition = _score_and_partition(
                    req, self.tree, self.kv_cache, node, seg_q, seg_len, page_size,
                    node_off=node_off, recipient_prefix_tokens=key.token_ids[:seg_q],
                    recipient_slots=merged[:seg_q], interior=True)
                runs = [(off, ln) for kind, off, ln in partition if kind == "KEEP"]
            else:
                n_front, n_back = _score_dag_merge_front_back(
                    key.token_ids, seg_q, seg_len, node, rid,
                    kv_cache=self.kv_cache, tree=self.tree, recipient_slots=merged[:seg_q],
                    d_repr_cache=self._d_repr_cache, donor_keys_cache=self._donor_keys_cache,
                    front_trimmable=SGLANG_SPLICE_FRONT_REPAIR,
                    head_h=_head_h_for(req, seg_q))
                n_front = -(-n_front // page_size) * page_size
                n_back = -(-n_back // page_size) * page_size
                runs = [(seg_q + n_front, seg_len - n_front - n_back)]
            keeps += [(off, ln, node, node_off + (off - seg_q)) for off, ln in runs if ln > 0]
        keep_end, gaps = agg_first_dag, []
        for off, ln, node, noff in sorted(keeps):
            if not gaps and off == keep_end:
                keep_end = off + ln  # still contiguous with the matched prefix
                continue
            lo = gaps[-1][0] + gaps[-1][1] if gaps else keep_end
            if off <= lo:
                cut = lo - off + page_size
                off, ln, noff = off + cut, ln - cut, noff + cut
            ln = ln // page_size * page_size
            if ln > 0:
                gaps.append((off, ln, node, noff))
        return keep_end, gaps

    def _set_insert_tag(self, req, token_ids=None):
        """SGLANG_DAG_TAG_DEBUG=1: nodes created by this insert record the
        request (its rid's trailing number + 1); splice dumps then carry the
        donor node's request as donor_tag (dag_splice._DONOR_TAG_FN).
        SGLANG_SPLICE_REPAIR_POLICY=provenance (takes precedence): they record
        the request's task tag (custom_params task_id; 0 = no task), which
        divergence.provenance_keep compares with a later reader's task."""
        if divergence_mod.TRACK_CREATORS:
            if token_ids is None:
                self.tree.set_insert_tag(0)  # unknown creator: never kept by these rules
            else:
                self.tree.set_insert_tag(divergence_mod.creator_register(req, token_ids))
            return
        if not _TAG_DEBUG:
            return
        m = re.search(r"(\d+)$", str(req.rid))
        self.tree.set_insert_tag(int(m.group(1)) + 1 if m else -1)

    def _with_trie_stretches(self, segs, merged, prefix_len):
        """SGLANG_SPLICE_CHAIN_TRIE: the walk can continue from a DAG hop
        through trie children (with SGLANG_DAG_HANG_BORROWED, a finished
        request's own text hangs there, so its next turn walks it). Those
        stretches are in the match but in no DAG segment, so the chain plan
        used to give them back for recompute. Add each as a segment (owner
        node found by its slots, which safe insert records) so it is planned
        like the others."""
        out = []
        for i, (q, ln, node, ins) in enumerate(segs):
            out.append((q, ln, node, ins))
            p = q + ln
            end = segs[i + 1][0] if i + 1 < len(segs) else prefix_len
            # prefix_len can exceed the matched slots (seen: prefix_len 3200,
            # len(merged) 3199 -> IndexError); stop at merged's end
            end = min(end, int(merged.shape[0]))
            while p < end:
                owner, off = self.tree.slot_owner_of(int(merged[p]))
                if owner == 0:
                    break
                nd = self.tree.node_device_indices(owner)
                run = min(end - p, int(nd.numel()) - int(off))
                if run <= 0 or not torch.equal(
                        nd[off:off + run].to(merged.device).long(), merged[p:p + run].long()):
                    break
                out.append((p, run, int(owner), int(self.tree.node_insert_offset(owner)) + int(off)))
                p += run
        return out

    def _store_own_copy(self, token_ids, kv_indices: torch.Tensor, end: int) -> torch.Tensor:
        """SGLANG_SPLICE_STORE_OWN_COPY: kv_indices with every tree-owned
        (borrowed) slot in [trie prefix, end) replaced by a fresh copy. Below
        the trie prefix nothing changes, so the duplicate-free bookkeeping in
        cache_finished_req is unaffected. Pool full after eviction: no copy."""
        vec = self.tree.match_prefix(list(token_ids[:end]), True)[0]
        start = sum(int(t.numel()) for t in vec) // self.page_size * self.page_size
        if start >= end:
            return kv_indices
        seg = kv_indices[start:end]
        borrowed = self.tree.owned_slot_mask(seg).to(seg.device)
        n = int(borrowed.sum())
        if n == 0:
            return kv_indices
        if self.token_to_kv_pool_allocator.available_size() < n:
            self.evict(EvictParams(num_tokens=n))
        new = self.token_to_kv_pool_allocator.alloc(n)
        if new is None:
            return kv_indices
        src = seg[borrowed]
        for k, v in zip(self.kv_cache.k_buffer, self.kv_cache.v_buffer):
            k[new] = k[src]
            v[new] = v[src]
        out = kv_indices.clone()
        out[start:end][borrowed] = new.to(out.dtype)
        self._own_copy_total = getattr(self, "_own_copy_total", 0) + n
        print(f"[OWN-COPY] copied={n} total={self._own_copy_total}", flush=True)
        return out

    def _insert(self, key: RadixKey, value: torch.Tensor) -> int:
        """
        Insert a key-value pair into the radix tree.
        Args:
            key (RadixKey): The key to insert, represented as a RadixKey.
            value (torch.Tensor): The value to associate with the key.
        Returns:
            int: Number of device indices that were already present in the tree before the insertion.
        """
        ongoing_write, length = self.tree.writing_through(key.token_ids, value)
        if self.cache_controller is None:
            assert len(ongoing_write) == 0, "Implementation error"
            return length

        raise NotImplementedError("Host cache is not supported yet")

    def dec_lock_ref(
        self, node: TreeNodeCpp, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        """
        Decrement the reference count of a node to root of the radix tree.
        Args:
            node (TreeNodeCpp): The handle of the node to decrement the reference count for.
        """
        self.tree.lock_ref(node, False)  # do not increment
        return DecLockRefResult()

    def inc_lock_ref(self, node: TreeNodeCpp) -> IncLockRefResult:
        """
        Increment the reference count of from a node to root of the radix tree.
        Args:
            node (TreeNodeCpp): The handle of the node to increment the reference count for.
        """
        self.tree.lock_ref(node, True)
        return IncLockRefResult()

    def evict(self, params: EvictParams) -> EvictResult:
        start_time = time.perf_counter()
        num_tokens = params.num_tokens
        evicted_device_indices = self.tree.evict(num_tokens)

        num_evicted = 0
        for indice in evicted_device_indices:
            num_evicted += len(indice)
            self.token_to_kv_pool_allocator.free(indice)

        if SGLANG_RADIX_EVICT_LOG and num_evicted > 0:
            print(
                f"[RADIX-EVICT] num_evicted={num_evicted} requested={num_tokens}",
                flush=True,
            )

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)

    def evictable_size(self):
        return self.tree.evictable_size()

    def protected_size(self):
        return self.tree.protected_size()

    def total_size(self):
        return self.tree.total_size()

    
    # ============================================================================

    
    def cache_finished_req(self, req: Req, is_insert: bool = True):
        set_request_bucket(self.tree, req)  # bucketed dynamic NTK key space
        #print(f"[CFR-END] rid={req.rid[:8]}", flush=True)
        assert req.req_pool_idx is not None
        exact = divergence_mod.exact_insert(req.rid)
        # the final insert below tags nodes with the task; keep it past release
        req._prov_task = divergence_mod.task_tag(req.rid)
        divergence_mod.release_request_budget(req.rid)

        kv_committed_len = req.pop_committed_kv_cache()

        token_ids = (req.origin_input_ids + req.output_ids)[:kv_committed_len]
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, :kv_committed_len
        ].to(dtype=torch.int64, copy=True)
        if SGLANG_KV_DUMP_DIR:
            _dump_prompt_kv(req, kv_indices, self.kv_cache)
        # SGLANG_SPLICE_XVER calibrations: compare against the donor while
        # this request's freshly computed slots are still its own
        if getattr(req, "xver_pending", None):
            record_xver_profiles(req, kv_indices, self.tree, self.kv_cache)
        # SGLANG_DAG_VERSIONS: a document this request computed itself because no
        # cached version was close enough becomes a new version
        if (getattr(req, "version_pending", None)
                or str(req.rid).startswith(VERSION_BUILD_RID_PREFIX)):
            record_versions(req, kv_indices, self.tree)
        if SGLANG_SPLICE_TREE_SIZE_DUMP:
            record_tree_size(req, self.tree)

        # Copied-infix requests own all their slots (was_infix_folded is False on
        # the copy path) but prefix_indices was inflated by the appended copied
        # region, which sits at interior token positions the tree won't match as a
        # prefix. Subtract that inflation so old_prefix_len reflects the real
        # matched prefix; the copied slots are inserted/freed like any owned slots.
        fold = int(getattr(req, "infix_fold_total", 0)) // self.page_size * self.page_size
        spl = int(getattr(req, "splice_fold_len", 0)) // self.page_size * self.page_size
        dag  = int(getattr(req, "dag_matched_len", 0)) // self.page_size * self.page_size
        old_prefix_len = len(req.prefix_indices) // self.page_size * self.page_size
        old_prefix_len = max(0, old_prefix_len - fold - dag - spl)

        page_aligned_overall_len = kv_committed_len // self.page_size * self.page_size

        owned = getattr(req, "infix_owned", None)
        has_owned = owned is not None and owned.numel() > 0

        if is_insert:
            # Insert the FULL committed sequence. Because the cloned infix slots
            # hold valid, position-correct KV and live at interior positions of
            # kv_indices, _insert adopts them into fresh tree nodes -> they become
            # first-class, EVICTABLE entries owned by the tree. We therefore do
            # NOT free `owned` here; the normal eviction path reclaims them once
            # the donor content ages out. We only free genuine duplicates that the
            # tree already held before this insert.
            self._set_insert_tag(req, token_ids)
            if exact:
                # background re-prefill (custom_params exact_insert): store its
                # exact KV where the trie walk finds it first, rather than
                # linking the cached copies the merging insert would pick
                self.tree.set_plain_insert(True)
                try:
                    new_prefix_len = self._insert(RadixKey(token_ids, req.extra_key), kv_indices)
                finally:
                    self.tree.set_plain_insert(bool(SGLANG_SPLICE_CONTENT_INDEX_ONLY
                                                    or SGLANG_SPLICE_PLAIN_INSERT))
            else:
                if SGLANG_SPLICE_STORE_OWN_COPY and SGLANG_DAG_INPLACE_SHARE:
                    kv_indices = self._store_own_copy(token_ids, kv_indices,
                                                      page_aligned_overall_len)
                new_prefix_len = self._insert(RadixKey(token_ids, req.extra_key), kv_indices)
            if SGLANG_DAG_SAFE_INSERT:
                for start, end in self.tree.last_insert_unadopted():
                    end = min(end, page_aligned_overall_len)
                    if start < end:
                        un = kv_indices[start:end]
                        if SGLANG_SPLICE_GAP_INPLACE:
                            # borrowed gap slots are the donor node's
                            un = un[~self.tree.owned_slot_mask(un).to(un.device)]
                        self.token_to_kv_pool_allocator.free(un)
            if SGLANG_DAG_INPLACE_SHARE and (getattr(req, "inplace_progress_len", 0)
                                         or getattr(req, "inplace_prefilled_len", 0)):
                # progress carried past the tree (cache_unfinished_req): the
                # rows beyond the tree's prefix were handled by the insert
                # above (adopted or reported unadopted), none are duplicates
                old_prefix_len = min(old_prefix_len, new_prefix_len)
            assert old_prefix_len <= new_prefix_len, (
                f"Wrong prefix indices: old={old_prefix_len} new={new_prefix_len} "
                f"fold={fold} dag={dag} plen={len(req.prefix_indices)} "
                f"committed={kv_committed_len} rid={req.rid[:8]}"
            )
            # free genuine duplicates BELOW the first dag hop only; at/after it,
            # kv_indices maps to donor slots this request does not own
            _dag_first = int(getattr(req, "dag_first_offset", 1 << 60))
            free_end = min(new_prefix_len, _dag_first)
            if old_prefix_len < free_end:
                dup = kv_indices[old_prefix_len:free_end]
                if SGLANG_DAG_SAFE_INSERT:
                    # The dag bookkeeping above can put this range over slots
                    # the request only borrowed (a shifted in-place hop:
                    # cache_unfinished_req refreshes dag_matched_len but not
                    # dag_first_offset). A slot a tree node owns is never the
                    # request's to free.
                    dup = dup[~self.tree.owned_slot_mask(dup).to(dup.device)]
                self.token_to_kv_pool_allocator.free(dup)
            # cloned slots are now tree-owned; relinquish our handle without freeing
            req.infix_owned = None
        else:
            # Not inserting -> the cloned slots are never adopted by the tree, so
            # this request must free the slots it genuinely owns to avoid a leak.
            if old_prefix_len < page_aligned_overall_len:
                mine = kv_indices[old_prefix_len:page_aligned_overall_len]
                if SGLANG_DAG_SAFE_INSERT:
                    # never free slots borrowed in place from a tree node
                    mine = mine[~self.tree.owned_slot_mask(mine).to(mine.device)]
                self.token_to_kv_pool_allocator.free(mine)
            if has_owned:
                kv_set = set(kv_indices[:page_aligned_overall_len].tolist())
                to_free = owned[
                    torch.tensor(
                        [int(x) not in kv_set for x in owned.tolist()],
                        device=owned.device,
                        dtype=torch.bool,
                    )
                ] if owned.numel() else owned
                if to_free.numel() > 0:
                    self.token_to_kv_pool_allocator.free(to_free)
            req.infix_owned = None
        if page_aligned_overall_len < kv_committed_len:
            self.token_to_kv_pool_allocator.free(kv_indices[page_aligned_overall_len:])

        self.dec_lock_ref(req.last_node)

        # donor nodes were locked while borrowed; release them now that the copy
        # has been adopted by (or freed from) the pool.
        for nid in getattr(req, "infix_locked_nodes", []):
            try:
                self.tree.lock_ref(nid, False)
            except Exception:
                pass
        req.infix_locked_nodes = []
        for nid in getattr(req, "dag_locked_nodes", []):
            try:
                self.tree.lock_ref(nid, False)
            except Exception as e:
                print(f"[DAG-UNLOCK-FAIL] nid={nid}: {e}", flush=True)
        req.dag_locked_nodes = []
        n_spl = len(getattr(req, "splice_locked_nodes", []))
        if n_spl:
            print(f"[SPLICE-UNLOCK] n={n_spl}", flush=True)
        for nid in getattr(req, "splice_locked_nodes", []):
            try:
                self.tree.lock_ref(nid, False)
            except Exception as e:
                print(f"[SPLICE-UNLOCK-FAIL] nid={nid}: {e}", flush=True)
        req.splice_locked_nodes = []
        if SGLANG_DEBUG_SLOT_AUDIT:
            # free + tree-held slots; in a one-request-at-a-time run the gap
            # to the pool size is what running requests hold, so it must not
            # grow from one finished request to the next
            free = self.token_to_kv_pool_allocator.available_size()
            held = self.tree.total_size()
            pool = self.token_to_kv_pool_allocator.size
            print(f"[SLOT-AUDIT] rid={req.rid} committed={kv_committed_len} "
                  f"plen={len(req.prefix_indices)} dag={dag} fold={fold} spl={spl} "
                  f"free={free} tree={held} unaccounted={pool - free - held}",
                  flush=True)
        try:
            s, c = self.tree_cache.debug_lock_sum()
            #print(f"[LOCKAUDIT] sum={s} nodes={c}", flush=True)
        except AttributeError:
            pass
    def cache_unfinished_req(self, req: Req, chunked=False):
        set_request_bucket(self.tree, req)  # bucketed dynamic NTK key space
        """Cache request when it is unfinished. Copied-infix requests own their
        slots but their prefix_indices is inflated by the appended copied region,
        which sits at interior token positions the tree won't match as a prefix.
        Subtract that inflation before the prefix-length comparison. The full
        committed sequence is inserted so the tree adopts the cloned infix slots
        as evictable nodes; we then refresh prefix_indices from the canonical
        tree slots ONLY for pure-trie matches: folded requests keep their own
        slots, and dag-touched matches (merged segments in the walk) must also
        keep their own slots, because the insert walk is trie-only and cannot
        guarantee the re-match recovers full prefill coverage."""
        assert req.req_pool_idx is not None

        token_ids = req.fill_ids
        prefill_len = len(token_ids)
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, :prefill_len
        ].to(dtype=torch.int64, copy=True)
        _hp = getattr(req, "head_probe", None)
        _d = os.environ.get("SGLANG_SPLICE_HEAD_PROBE_DUMP_DIR")
        if _d and _hp is not None and _hp.get("h") is None:
            from sglang.srt.mem_cache import divergence as _dv
            _nl = getattr(self.kv_cache, "layer_num", None) or self.kv_cache.num_layers
            _vb = self.kv_cache.get_value_buffer(_dv.resolve_probe_layer(_nl))
            os.makedirs(_d, exist_ok=True)
            torch.save({"fresh": _vb[kv_indices.to(_vb.device)].float().cpu(),
                        "prefill_len": prefill_len, "prefix_len": len(req.prefix_indices)},
                       os.path.join(_d, f"{req.rid}.r1.pt"))

        fold = int(getattr(req, "infix_fold_total", 0)) // self.page_size * self.page_size
        spl = int(getattr(req, "splice_fold_len", 0)) // self.page_size * self.page_size
        dag  = int(getattr(req, "dag_matched_len", 0)) // self.page_size * self.page_size
        old_prefix_len = len(req.prefix_indices) // self.page_size * self.page_size
        old_raw = old_prefix_len
        old_prefix_len = max(0, old_prefix_len - fold - dag - spl)
        self._set_insert_tag(req, token_ids)
        if SGLANG_DAG_SAFE_INSERT:
            # the request still uses its slots: leave anything past a shared
            # donor range to it rather than hang it under the donor unlocked
            self.tree.set_insert_stop_at_owned(True)
            try:
                new_prefix_len = self._insert(RadixKey(token_ids, req.extra_key), kv_indices)
            finally:
                self.tree.set_insert_stop_at_owned(False)
        else:
            new_prefix_len = self._insert(RadixKey(token_ids, req.extra_key), kv_indices)

        if SGLANG_DAG_INPLACE_SHARE and (getattr(req, "inplace_progress_len", 0)
                                         or getattr(req, "inplace_prefilled_len", 0)):
            # prefix_indices was carried past what the tree could record (see
            # the stall handling below): positions beyond the tree's prefix
            # are this request's own or borrowed slots, not duplicates.
            old_prefix_len = min(old_prefix_len, new_prefix_len)
        assert old_prefix_len <= new_prefix_len, (
            f"old={old_prefix_len} new={new_prefix_len} fold={fold} dag={dag} "
            f"old_raw={old_raw} plen={len(req.prefix_indices)} prefill={prefill_len} "
            f"page={self.page_size}"
        )

        new_indices_vec, _, new_last_node, _, _dag_segs = self.tree.match_prefix(
            RadixKey(token_ids, req.extra_key).token_ids
        )
        new_indices = self._merge_tensor(new_indices_vec)
        assert new_prefix_len <= len(new_indices)

        # dag hops in THIS match inflate any refreshed prefix_indices below;
        # account them so finish-time subtraction stays correct, and remember
        # that the match was not pure-trie.
        if _dag_segs:
            # Aggregate (first hop), matching match_prefix's agg_dag_len --
            # this is the bookkeeping quantity ("how much of the current
            # prefix is dag-touched"), NOT the last-segment quantity
            # match_prefix uses for its own scoring/trim decision. The two
            # must stay in the same definition or this recomputation and the
            # value stored via MatchResult.dag_matched_len disagree on what's
            # dag-inflated, corrupting the old_prefix_len subtraction above
            # and tripping the old<=new assertion below.
            _first = min(int(s.query_offset) for s in _dag_segs)
            _total = sum(int(t.numel()) for t in new_indices_vec)
            _dag_len = _total - _first     # everything at/after first hop
        else:
            _dag_len = 0
        req.dag_matched_len = max(
            int(getattr(req, "dag_matched_len", 0)), _dag_len
        )
        _dag_in_match = _dag_len > 0

        # Free-and-adopt the canonical tree slots. Skip for copied-infix requests
        # (double-free via the copied region) AND for dag-touched matches (the
        # canonical slots include merged segments without rotation metadata or
        # locks; the insert walk is trie-only so coverage may also fall short).
        if fold == 0 and not _dag_in_match and old_prefix_len < new_prefix_len:
            dup = kv_indices[old_prefix_len:new_prefix_len]
            if SGLANG_DAG_SAFE_INSERT:
                # Slots this request borrowed in place (a DAG hop) are a tree
                # node's, not the request's: swap them out, never free them.
                dup = dup[~self.tree.owned_slot_mask(dup).to(dup.device)]
            self.token_to_kv_pool_allocator.free(dup)
            reused_indices = new_indices[old_prefix_len:new_prefix_len]
            self.req_to_token_pool.req_to_token[
                req.req_pool_idx, old_prefix_len:new_prefix_len
            ] = reused_indices

        if req.last_node != new_last_node:
            self.dec_lock_ref(req.last_node)
            self.inc_lock_ref(new_last_node)

        # SGLANG_DAG_INPLACE_SHARE: the insert above stops at the first slot
        # this request borrowed in place, so the tree cannot hold the rows it
        # computed after that. The next round re-matches the tree
        # (init_next_round_input), would come back short, and would recompute
        # the same rows into fresh slots every round until the pool ran dry.
        # Record the real progress on the request instead; the next round
        # continues from its own req_to_token row.
        stalled = (SGLANG_DAG_INPLACE_SHARE
                   and len(new_indices) + self.page_size <= prefill_len)
        req.inplace_progress_len = prefill_len if stalled else 0
        # Rows this request has prefilled so far (its req_to_token row holds
        # them whether or not prefix_indices is refreshed below -- a
        # dag-touched request keeps its old, shorter prefix_indices).
        # init_next_round_input continues from here.
        req.inplace_prefilled_len = prefill_len if SGLANG_DAG_INPLACE_SHARE else 0

        # Refresh prefix_indices from the canonical tree slots ONLY for a pure
        # trie match. Folded requests keep prefix_indices as-is (still decoding
        # against those exact slots); dag-touched requests likewise keep their
        # own slots — the old invariant (re-match recovers full prefill within
        # one page) does not hold once merges replace trie-node creation.
        if fold == 0 and not _dag_in_match and not stalled:
            assert len(new_indices) <= prefill_len < len(new_indices) + self.page_size, (
                f"rid={req.rid} rematch={len(new_indices)} prefill={prefill_len} "
                f"old={old_prefix_len} new={new_prefix_len} old_raw={old_raw} "
                f"dag={dag} spl={spl} req_dag_len={getattr(req, 'dag_matched_len', 0)} "
                f"segs={len(_dag_segs)} page={self.page_size}"
            )
            if self.page_size != 1 and len(new_indices) < prefill_len:
                req.prefix_indices = torch.cat(
                    [new_indices, kv_indices[len(new_indices):]]
                )
            else:
                req.prefix_indices = new_indices
            if SGLANG_SPLICE_FOLD_ACCOUNTING_FIX:
                # prefix_indices is now the tree's own slots, fold copies
                # included (the insert above adopted them): nothing in it is
                # fold-inflated any more. Leaving splice_fold_len set made
                # cache_finished_req's old_prefix_len too small, and it freed
                # ~a whole document of tree-owned slots per folded request.
                req.splice_fold_len = 0
        if SGLANG_SPLICE_FOLD_ACCOUNTING_FIX:
            req.pending_fold_slots = []  # consumed by this prefill
        req.last_node = new_last_node
    
    
    def pretty_print(self):
        return self.tree.debug_print()


# SGLANG_SPLICE_TIMING=1 (debug): time this cache's lookup and inserts under
# the same names for the stock radix cache and the C++ DAG tree.
from sglang.srt.mem_cache import splice_timing as _st

if _st.ENABLED:
    for _name, _label in (("match_prefix", "cache.match_prefix"),
                          ("cache_finished_req", "cache.insert_finished"),
                          ("cache_unfinished_req", "cache.insert_unfinished")):
        def _wrap(self, *a, _f=getattr(RadixCacheCpp, _name), _label=_label, **k):
            with _st.timed(_label):
                return _f(self, *a, **k)
        setattr(RadixCacheCpp, _name, _wrap)
