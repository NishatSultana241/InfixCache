# ── (b) the splice ── model_runner or scheduler, after prepare_for_extend
# has written req_to_token for the batch (donor slots resolvable, own
# slots allocated). k_buffer/v_buffer: [num_slots, heads, head_dim] per layer.

import collections
import hashlib
import json
import numpy as np
import torch
from sglang.srt.mem_cache import divergence as divergence_mod
import os
from sglang.srt.mem_cache.splice_timing import timed as _timed

# Copy path (SGLANG_DAG_INPLACE_SHARE=0): a span moved by delta positions is
# rotated with the served model's own RoPE frequencies (rope_spec, built from
# the model config by ModelRunner). This used to read SGLANG_ROPE_THETA
# (default 1e6, Qwen), which was wrong for Llama (5e5) and for any scaled
# RoPE (llama3, yarn). The env var is now ignored (warned once).
from sglang.srt.layers.rotary_embedding.rope_spec import (
    get_model_rope_spec, rotate_by_delta, splice_supported)

_ROPE_WARNED = set()


def _model_spec():
    spec = get_model_rope_spec()
    legacy = os.environ.get("SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA")
    if legacy and spec is not None:
        # Ablation only: reproduce the pre-fix copy path (plain RoPE at this
        # theta, regardless of the model's scaling).
        from sglang.srt.layers.rotary_embedding.rope_spec import RopeSpec, compute_inv_freq
        inv, _ = compute_inv_freq("default", float(legacy), spec.head_dim, {}, None)
        if "legacy" not in _ROPE_WARNED:
            _ROPE_WARNED.add("legacy")
            import logging
            logging.getLogger(__name__).warning(
                f"SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA={legacy}: copy path uses PLAIN RoPE "
                f"(ablation of the pre-fix behavior), not {spec.describe()}")
        return RopeSpec("default", float(legacy), spec.head_dim, spec.head_dim, True,
                        tuple(inv.tolist()), 1.0)
    if spec is None:
        raise RuntimeError("InfixCache copy path: no RoPE spec for the served model "
                           "(rope_spec.set_model_rope_spec was not called)")
    if "SGLANG_ROPE_THETA" in os.environ and "theta" not in _ROPE_WARNED:
        _ROPE_WARNED.add("theta")
        import logging
        logging.getLogger(__name__).warning(
            f"SGLANG_ROPE_THETA={os.environ['SGLANG_ROPE_THETA']} is ignored; the copy path "
            f"rotates moved spans with the model config ({spec.describe()})")
    return spec


def shift_k(k, delta, p_old=None):
    """Move post-RoPE cached keys by delta positions with the model's RoPE."""
    return rotate_by_delta(k, delta, _model_spec(), p_old)


_SHIFT_GROUP_BYTES = 256 << 20  # bound on the stacked fp32 working set


def _bucket_mismatch(req, slots):
    from sglang.srt.layers.rotary_embedding.rope_spec import bucket_match_len
    return bucket_match_len(req, slots) < int(slots.numel())


def _req_spec(req):
    """The rotation a request's KV uses (its NTK bucket under bucketed dynamic NTK)."""
    from sglang.srt.layers.rotary_embedding.rope_spec import request_spec
    return request_spec(req) if req is not None else None


def _tag_own(req, own):
    from sglang.srt.layers.rotary_embedding.rope_spec import request_bucket, tag_slots
    tag_slots(own, request_bucket(req))


def shifted_keys(pool, src, delta, num_layers, p_old=None, spec=None):
    """Yield (layer_id, K[src] moved by delta) for every layer. Layers are
    rotated together in groups (one rotation for many layers instead of ~15
    small kernels per layer); delta None yields the keys unchanged."""
    if delta is None:
        spec = None
    elif spec is None or os.environ.get("SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA"):
        spec = _model_spec()
    group = 1
    if spec is not None:
        row = pool.get_key_buffer(0)[0].numel()  # heads * head_dim
        per_layer = max(1, int(src.numel()) * row * 4 * 4)  # fp32 + temporaries
        group = max(1, min(num_layers, _SHIFT_GROUP_BYTES // per_layer))
    for g0 in range(0, num_layers, group):
        ids = list(range(g0, min(num_layers, g0 + group)))
        ks = [pool.get_key_buffer(i)[src] for i in ids]
        if delta is not None:
            ks = rotate_by_delta(torch.stack(ks), delta, spec, p_old).unbind(0)
        yield from zip(ids, ks)


def across_keys(pool, src, p_old, spec_b1, p_new, spec_b2, num_layers):
    """shifted_keys for a span computed in another NTK bucket: yield
    (layer_id, K[src] re-rotated from spec_b1 at p_old to spec_b2 at p_new)."""
    from sglang.srt.layers.rotary_embedding.rope_spec import rotate_across
    row = pool.get_key_buffer(0)[0].numel()
    per_layer = max(1, int(src.numel()) * row * 4 * 4)
    group = max(1, min(num_layers, _SHIFT_GROUP_BYTES // per_layer))
    for g0 in range(0, num_layers, group):
        ids = list(range(g0, min(num_layers, g0 + group)))
        ks = torch.stack([pool.get_key_buffer(i)[src] for i in ids])
        yield from zip(ids, rotate_across(ks, p_old, spec_b1, p_new, spec_b2).unbind(0))


def _cross_bucket_specs(req, b1):
    """(donor spec, reader spec) for a cross-bucket copy. The ablation
    SGLANG_ROPE_CROSS_BUCKET_DEBUG_DONOR_FREQ=1 keeps the donor's frequencies."""
    from sglang.srt.layers.rotary_embedding.rope_spec import bucket_spec
    s1 = bucket_spec(get_model_rope_spec(), b1)
    if os.environ.get("SGLANG_ROPE_CROSS_BUCKET_DEBUG_DONOR_FREQ") == "1":
        return s1, s1
    return s1, _req_spec(req)


def splice_rope_ok():
    """False (logged once) when the model's RoPE makes cross-offset reuse inexact."""
    ok, why = splice_supported(get_model_rope_spec())
    if not ok and "splice" not in _ROPE_WARNED:
        _ROPE_WARNED.add("splice")
        import logging
        logging.getLogger(__name__).warning(f"InfixCache: {why}")
    return ok
# SGLANG_DAG_INPLACE_SHARE: cached K carries no RoPE (the attention kernel
# applies it by position), so copied KV is valid at any offset as-is.
SGLANG_DAG_INPLACE_SHARE = os.environ.get("SGLANG_DAG_INPLACE_SHARE", "0") == "1"
# SGLANG_SPLICE_GAP_INPLACE (needs SGLANG_DAG_INPLACE_SHARE and
# SGLANG_DAG_SAFE_INSERT): the KEEP runs interior repair leaves between its
# recomputed blocks (materialize_front_repair_gaps) borrow the donor's slots
# instead of copying them into fresh ones. The donor node stays locked for the
# request's lifetime; the free paths skip slots a tree node owns. Also applies
# to find_gap_spans' gaps (SGLANG_SPLICE_GAP_FOLD_ENABLE).
SGLANG_SPLICE_GAP_INPLACE = (SGLANG_DAG_INPLACE_SHARE
                             and os.environ.get("SGLANG_SPLICE_GAP_INPLACE", "0") == "1")

# Separate opt-in from SGLANG_DAG_SPLICE/SGLANG_SPLICE_FOLD_ENABLE/
# SGLANG_SPLICE_GAP_FOLD_ENABLE: without this, wiring divergence-guided
# recompute in would silently change behavior (recompute up to r_max, 30%
# default) for any deployment that already has fold enabled. Default off
# keeps today's fold-only behavior the default; r_max=0 alone is NOT enough
# to guarantee that once this module is imported by the fold path.
SGLANG_SPLICE_DIVERGENCE_ENABLE = (
    os.environ.get("SGLANG_SPLICE_DIVERGENCE_ENABLE", "0") == "1"
)
# Independent of SGLANG_SPLICE_DIVERGENCE_ENABLE: applies a selector's real,
# possibly non-contiguous KEEP/RECOMPUTE island partition (_score_and_partition)
# instead of collapsing to a single trailing trim (_score_and_trim). See
# _score_and_partition/_splice_fold_scatter below.
SGLANG_SPLICE_SCATTER_ENABLE = (
    os.environ.get("SGLANG_SPLICE_SCATTER_ENABLE", "0") == "1"
)
SGLANG_SPLICE_DUMP_JSONL = os.environ.get("SGLANG_SPLICE_DUMP_JSONL")
# Real front-band repair. Without it both the Phase-A DAG merge and the
# leading-edge fold can only trim a span's TAIL (front_trimmable=False), so
# BoundaryBandSelector's front picks -- the tokens right after the splice
# boundary, weighted 2:1 -- are silently dropped and realized recompute caps
# at ~r/2. With it, a span whose selection includes a front band is not
# folded/matched as prefix; instead the front band is left to ordinary
# compute and the rest is reused as a gap span (req.front_repair_gaps,
# consumed by materialize_front_repair_gaps via the gap-fold machinery, so it
# also requires SGLANG_SPLICE_GAP_FOLD_ENABLE=1).
SGLANG_SPLICE_FRONT_REPAIR = (
    os.environ.get("SGLANG_SPLICE_FRONT_REPAIR", "0") == "1"
    and os.environ.get("SGLANG_SPLICE_GAP_FOLD_ENABLE") == "1"
)
# Interior repair: recompute the selector's picks wherever they are in the
# spliced span, not just its two edges. Measured (KV dumps, qasper, 2026-09-29):
# a reused document's KV error is spread across the whole document, so edge
# repair left the middle -- and the answer -- unchanged. The span is split
# into SGLANG_SPLICE_REPAIR_BLOCK-token blocks; the blocks holding the most
# selector picks are recomputed until the budget is used, the leading KEEP
# block run stays in the prefix as before, and every later KEEP run is reused
# as its own gap span (req.front_repair_gaps). Pair with
# SGLANG_SPLICE_SELECTOR=frequency for content-based picks. Takes precedence
# over SGLANG_SPLICE_FRONT_REPAIR; needs SGLANG_SPLICE_GAP_FOLD_ENABLE=1.
SGLANG_SPLICE_INTERIOR_REPAIR = (
    os.environ.get("SGLANG_SPLICE_INTERIOR_REPAIR", "0") == "1"
    and os.environ.get("SGLANG_SPLICE_GAP_FOLD_ENABLE") == "1"
)
SGLANG_SPLICE_REPAIR_BLOCK = int(os.environ.get("SGLANG_SPLICE_REPAIR_BLOCK", "64"))
# Edit-point repair (provenance policy): recompute the first K tokens of each
# same-task span; 0 = off (_score_and_partition_impl)
SGLANG_SPLICE_EDIT_REPAIR = int(os.environ.get("SGLANG_SPLICE_EDIT_REPAIR", "0"))
# Exact-context reuse: keep a span unrepaired when its donor's cached context
# equals the reader's (_exact_context); 0 = off
SGLANG_SPLICE_EXACT_CONTEXT = os.environ.get("SGLANG_SPLICE_EXACT_CONTEXT", "0") == "1"


def _exact_context(req, tree, node_id, node_off, q_off):
    """divergence.exact_context: the donor node's creator computed this span
    at q_off under exactly fill_ids[:q_off] (creator ids, not the m_parent
    chain, which runs through other requests' paths once nodes are borrowed)."""
    with _timed("splice.exact_context"):
        try:
            ins = int(tree.node_insert_offset(node_id))
        except Exception:
            return False
        return divergence_mod.exact_context(req.fill_ids, node_id, node_off, q_off, ins)
# Cross-version sensitivity (rides on SGLANG_SPLICE_INTERIOR_REPAIR). The first
# splice of a chunk is recomputed in full; when that request finishes, its
# fresh probe-layer V is compared with the donor's cached V, and the per-block
# relative deviation is kept as that chunk's sensitivity profile
# (record_xver_profiles). Later splices of the same chunk score
# d = mean token deviation and spend the r(d) budget on the most-changed
# blocks, instead of d_struct/d_repr and the selector's picks. V carries no
# RoPE, so the two versions compare as-is at any offset.
SGLANG_SPLICE_XVER = os.environ.get("SGLANG_SPLICE_XVER", "0") == "1"
SGLANG_SPLICE_XVER_MAX_PROFILES = int(os.environ.get("SGLANG_SPLICE_XVER_MAX_PROFILES", "4096"))
# Optional JSON file the profiles are loaded from at startup and saved to as
# they are built, so one calibration run can serve later runs (otherwise every
# engine restart recomputes each chunk's first splice in full again).
SGLANG_SPLICE_XVER_PROFILE_PATH = os.environ.get("SGLANG_SPLICE_XVER_PROFILE_PATH")
# Question-aware block choice for interior repair, an offline experiment: a
# JSON {request index: per-prompt-token attention from the question} (see
# experiment2/question_attention.py), keyed by the "<arm>-<qi>" rid suffix.
# A block's weight is the attention its tokens receive -- times its profile
# deviation when SGLANG_SPLICE_XVER is on -- and the budget goes to the
# heaviest blocks. Requests absent from the file keep the normal choice.
SGLANG_SPLICE_BLOCK_WEIGHTS = os.environ.get("SGLANG_SPLICE_BLOCK_WEIGHTS")
_block_weights = {}
if SGLANG_SPLICE_BLOCK_WEIGHTS:
    with open(SGLANG_SPLICE_BLOCK_WEIGHTS) as _f:
        _block_weights = json.load(_f)
# Version study (experiment5, an offline measurement): does a donor version
# computed under a context closer to the recipient's damage fewer answers?
# Every interior-repair splice dumps its scores even at a zero budget, plus
# d_ctx (_context_distance); every xver calibration ignores stored profiles,
# so each request recomputes its splice in full and dumps the measured
# deviation of that version from the fresh KV (xver_d) instead of keeping a
# profile.
SGLANG_SPLICE_VERSION_STUDY = os.environ.get("SGLANG_SPLICE_VERSION_STUDY", "0") == "1"
SGLANG_SPLICE_CTX_TOKENS = int(os.environ.get("SGLANG_SPLICE_CTX_TOKENS", "64"))
# Version study budget sweep: JSON {rid suffix "<qi>-<version>": per-block
# deviation list} measured for that exact version by an earlier study run.
# A request found here splices at the fixed SGLANG_SPLICE_RMIN=RMAX budget
# and recomputes its most-deviated blocks first (an oracle block choice, the
# best case for that budget) instead of calibrating.
SGLANG_SPLICE_STUDY_BLOCKS = os.environ.get("SGLANG_SPLICE_STUDY_BLOCKS")
_study_blocks = {}
if SGLANG_SPLICE_VERSION_STUDY and SGLANG_SPLICE_STUDY_BLOCKS:
    with open(SGLANG_SPLICE_STUDY_BLOCKS) as _f:
        _study_blocks = json.load(_f)
# Document versions (SGLANG_DAG_VERSIONS=1, also read by tree_v2_impl.h, which
# then never shares a DAG hop in place): a document may be cached several
# times, each computed under a different preceding context. At each fold the
# request copies the version whose context is closest to its own
# (_context_distance); when even the closest is above
# SGLANG_DAG_VERSION_MAX_DCTX it computes the document itself, and that
# result is registered as a new version for later requests. Splice copies the
# tree also stores are never registered: their KV is the donor's, not one
# computed under their own context.
SGLANG_DAG_VERSIONS = os.environ.get("SGLANG_DAG_VERSIONS", "0") == "1"
SGLANG_DAG_VERSIONS_MAX = int(os.environ.get("SGLANG_DAG_VERSIONS_MAX", "4"))
SGLANG_DAG_VERSION_MAX_DCTX = float(os.environ.get("SGLANG_DAG_VERSION_MAX_DCTX", "0.30"))
# Head-probe divergence (SGLANG_SPLICE_HEAD_PROBE=1; needs SGLANG_DAG_INPLACE_SHARE
# and SGLANG_SPLICE_INTERIOR_REPAIR): the repair budget of a document shared in
# place comes from how far its cached KV is from this request's own, measured
# on its first SGLANG_SPLICE_HEAD_PROBE_TOKENS tokens. Prefill runs in two
# rounds (radix_cache_cpp.py _apply_head_probe): round 1 computes the head
# under the request's context (causal attention makes it exact), round 2
# compares it with the cached head at the probe layer -- h, mean per-token
# relative V deviation, experiment5's head256 -- shares the rest in place and
# repairs it with budget r(d), d = clamp((h - LO) / (HI - LO), 0, 1). In
# experiment5's graded-context test (vldb_submission/experiment5/graded/) the
# budget that recovers an answer rose with h; arm D's own d did not track it.
SGLANG_SPLICE_HEAD_PROBE = os.environ.get("SGLANG_SPLICE_HEAD_PROBE", "0") == "1"
SGLANG_SPLICE_HEAD_PROBE_TOKENS = int(os.environ.get("SGLANG_SPLICE_HEAD_PROBE_TOKENS", "256"))
SGLANG_SPLICE_HEAD_LO = float(os.environ.get("SGLANG_SPLICE_HEAD_LO", "0.2"))
SGLANG_SPLICE_HEAD_HI = float(os.environ.get("SGLANG_SPLICE_HEAD_HI", "0.5"))


def head_probe_deviation(kvcache, fresh_slots, donor_slots):
    """h: mean per-token ||v_fresh - v_cached|| / ||v_cached|| at the probe
    layer (V has no RoPE, so the two compare at any offset); the same measure
    as record_xver_profiles, summed across TP ranks so every rank agrees."""
    # The overlap scheduler prepares round 2 while round 1's forward may still
    # be writing the head's KV on the GPU; without this the probe read whatever
    # those slots held before (found as h ~ 1.0 for every request whose slots
    # last held other tokens). Once per probed request.
    torch.cuda.synchronize()
    num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
    v_buf = kvcache.get_value_buffer(divergence_mod.resolve_probe_layer(num_layers))
    n = min(fresh_slots.numel(), donor_slots.numel())
    v_new = v_buf[fresh_slots[:n].to(v_buf.device, dtype=torch.long)].float().reshape(n, -1)
    v_old = v_buf[donor_slots[:n].to(v_buf.device, dtype=torch.long)].float().reshape(n, -1)
    sq = torch.stack([(v_new - v_old).pow(2).sum(1), v_old.pow(2).sum(1)])
    if divergence_mod._tp_world_size() > 1:
        sq = divergence_mod._tp_all_reduce_sum(sq)
    return float((sq[0].sqrt() / sq[1].sqrt().clamp_min(1e-6)).clamp(max=1.0).mean())


def head_probe_d(h):
    return max(0.0, min(1.0, (h - SGLANG_SPLICE_HEAD_LO)
                        / max(1e-6, SGLANG_SPLICE_HEAD_HI - SGLANG_SPLICE_HEAD_LO)))


# Gap-path head probe (SGLANG_SPLICE_GAP_PROBE=1; needs SGLANG_DAG_INPLACE_SHARE,
# SGLANG_SPLICE_INTERIOR_REPAIR and SGLANG_SPLICE_PROBE_SAME_ROUND). The head
# probe above only sees a document the match walk reaches contiguously; with
# the question before the paragraphs every reused paragraph is a mid-prompt
# gap instead. Round 1 (gap_probe_step): the request's first reuse run of at
# least SGLANG_SPLICE_HEAD_PROBE_TOKENS + 16 tokens is held back and the
# prefill stops after its first SGLANG_SPLICE_HEAD_PROBE_TOKENS tokens
# (req.head_probe_cap, schedule_policy.py), so the request computes that head
# under its own context. Round 2: h = the head's deviation from the cached
# copy's head; the rest of that run is folded back in and every reused run of
# the request gets the budget r(d), d = head_probe_d(h) (_score_and_partition).
# A request with no run long enough uses the median h measured so far.
SGLANG_SPLICE_GAP_PROBE = os.environ.get("SGLANG_SPLICE_GAP_PROBE", "0") == "1"
_gap_probe_hs = []


def gap_probe_h(req):
    """The h that sets this request's budget, or None (no probe yet)."""
    gp = getattr(req, "gap_probe", None)
    if gp is None:
        return None
    if gp.get("h") is not None:
        return gp["h"]
    if gp.get("none") and _gap_probe_hs:
        return float(np.median(_gap_probe_hs))
    return None


def gap_probe_step(req, tree_cache, plan, min_reuse):
    """Called once per round before the fold and gap search; returns the plan
    those should use. See SGLANG_SPLICE_GAP_PROBE."""
    if not SGLANG_SPLICE_GAP_PROBE:
        return plan
    H = SGLANG_SPLICE_HEAD_PROBE_TOKENS
    tree = tree_cache.tree
    page_size = getattr(tree_cache, "page_size", 1) or 1
    cursor = len(req.prefix_indices)
    gp = getattr(req, "gap_probe", None)
    if gp is None:
        # round 1: the first reuse run long enough to probe
        for kind, q_off, length, node_id, node_off in plan:
            if kind != 1 or q_off < cursor or q_off % page_size:
                continue
            length = min(length, len(req.fill_ids) - 1 - q_off) // page_size * page_size
            if length < H + min_reuse:
                continue
            try:
                if tree.node_tokens(node_id)[node_off:node_off + length] != \
                        req.fill_ids[q_off:q_off + length]:
                    continue
            except RuntimeError:
                continue
            req.gap_probe = {"q_off": q_off, "len": length, "node": node_id,
                             "node_off": node_off, "h": None}
            req.head_probe_cap = q_off + H
            # nothing at or past the probed run is reused this round
            return [s for s in plan if s[1] < q_off]
        req.gap_probe = {"h": None, "none": True, "why": "no run long enough"}
        return plan
    if gp.get("h") is not None or gp.get("none"):
        return plan
    q_off, length, node_id, node_off = gp["q_off"], gp["len"], gp["node"], gp["node_off"]
    if cursor < q_off + H:
        return [s for s in plan if s[1] < q_off]  # head not computed yet
    req.head_probe_cap = None
    try:
        if tree.node_tokens(node_id)[node_off:node_off + length] != \
                req.fill_ids[q_off:q_off + length]:
            raise RuntimeError("cached copy changed")
        donor = tree.node_device_indices(node_id)[node_off:node_off + H]
    except RuntimeError:
        gp["none"] = True  # evicted/split since round 1: fall back to the median
        gp["why"] = "cached copy changed"
        return plan
    pool = tree_cache.token_to_kv_pool_allocator
    gp["h"] = head_probe_deviation(pool._kvcache, req.prefix_indices[q_off:q_off + H], donor)
    _gap_probe_hs.append(gp["h"])
    if cursor == q_off + H:
        # fold the rest of the probed run back in at the leading edge
        rest = (1, q_off + H, length - H, node_id, node_off + H)
        plan = [s for s in plan if s[1] < q_off] + [rest] + \
               [s for s in plan if s[1] >= q_off + length]
    return plan


# Context-overlap divergence (SGLANG_SPLICE_CTX_JACCARD=1): arm D's end-trim
# budget comes from d = 1 - Jaccard(token set of the donor's ancestor path,
# token set of the request's prefix) -- token ids only, no KV read, no extra
# prefill. In experiment5's graded-context test (section 9) it tracked the
# budget that recovers an answer better than arm D's own d (+0.43 vs +0.39
# within question), below the head probe (+0.50).
SGLANG_SPLICE_CTX_JACCARD = os.environ.get("SGLANG_SPLICE_CTX_JACCARD", "0") == "1"


# SGLANG_SPLICE_REPAIR_EVERY_SPLICE=1: a scored span always gets repaired -- a
# zero budget becomes 1 token, and if the selector's picks all land where they
# can't be applied (e.g. the front band of a non-front-trimmable span), the
# budget is applied as a tail trim instead. The score still sets the amount.
# Spans below SGLANG_SPLICE_MIN_REUSE stay unscored and unrepaired.
SGLANG_SPLICE_REPAIR_EVERY_SPLICE = os.environ.get("SGLANG_SPLICE_REPAIR_EVERY_SPLICE", "0") == "1"
# SGLANG_SPLICE_REPAIR_CHAIN=1: when Phase A's match chains through several
# cached nodes, score and repair EVERY segment -- at its opening (front
# repair), its tail, or interior blocks (interior repair) -- not just the
# last; the earlier ones used to keep their donor KV untouched
# ("unscored_chain"), so RMAX=100% could still recompute only the last
# segment. Reused runs after the first become gap spans
# (RadixCacheCpp._chain_repair_plan); needs SGLANG_SPLICE_GAP_FOLD_ENABLE=1.
SGLANG_SPLICE_REPAIR_CHAIN = os.environ.get("SGLANG_SPLICE_REPAIR_CHAIN", "0") == "1"
# SGLANG_SPLICE_CHAIN_TRIE=1 (2026-10-22, default off): the chain plan also
# keeps the trie-matched stretches that follow a DAG hop (see
# RadixCacheCpp._with_trie_stretches); off = those are recomputed, as before.
SGLANG_SPLICE_CHAIN_TRIE = os.environ.get("SGLANG_SPLICE_CHAIN_TRIE", "0") == "1"


# SGLANG_SPLICE_JACCARD_SHUFFLE=<splice dump .jsonl of a real-Jaccard run>:
# ablation control. Each splice gets a Jaccard value drawn from that run's
# recorded values instead of its own -- same budget distribution (so the same
# expected recompute cost), but unrelated to this splice's context. The draw is
# keyed by a hash of both token lists, so a rerun picks the same values.
SGLANG_SPLICE_JACCARD_SHUFFLE = os.environ.get("SGLANG_SPLICE_JACCARD_SHUFFLE")
_jaccard_pool = None


def _load_jaccard_pool(path):
    seen, pool = set(), []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            j = r.get("ctx_jaccard")
            key = (r.get("rid"), r.get("q_off"), r.get("donor_id"), r.get("path"))
            if j is None or key in seen:  # splice dumps can repeat a record
                continue
            seen.add(key)
            pool.append(float(j))
    if not pool:
        raise RuntimeError(f"SGLANG_SPLICE_JACCARD_SHUFFLE: no ctx_jaccard values in {path}")
    return sorted(pool)


# SGLANG_SPLICE_NEIGHBOR=1: replace the Jaccard similarity with a neighbor
# check -- how many of the tokens right before the chunk are identical on both
# sides (common suffix of the donor's ancestor path and the request's prefix),
# capped at SGLANG_SPLICE_NEIGHBOR_TOKENS. The same preceding paragraph gives
# 1.0 (d = 0, no repair); a different one gives ~0 (the full RMAX budget).
# Jaccard over the whole history read ~0.05 for nearly every splice on the
# shared-paragraph workload and could not tell chunks apart.
SGLANG_SPLICE_NEIGHBOR = os.environ.get("SGLANG_SPLICE_NEIGHBOR", "0") == "1"
SGLANG_SPLICE_NEIGHBOR_TOKENS = int(os.environ.get("SGLANG_SPLICE_NEIGHBOR_TOKENS", "128"))


def neighbor_similarity(donor_prefix_tokens, recipient_prefix_tokens):
    a, b = list(donor_prefix_tokens), list(recipient_prefix_tokens)
    k = SGLANG_SPLICE_NEIGHBOR_TOKENS
    m = 0
    while m < k and m < len(a) and m < len(b) and a[-1 - m] == b[-1 - m]:
        m += 1
    return m / k


# SGLANG_SPLICE_JACCARD_DIRECT=1: d = Jaccard itself instead of 1 - Jaccard,
# so with SGLANG_SPLICE_RMAX=1.0 the recompute ratio is the Jaccard value
# (more shared context -> more recompute). Used by every Jaccard override site.
SGLANG_SPLICE_JACCARD_DIRECT = os.environ.get("SGLANG_SPLICE_JACCARD_DIRECT", "0") == "1"


def jaccard_d(jac):
    return jac if SGLANG_SPLICE_JACCARD_DIRECT else 1.0 - jac


def ctx_jaccard(donor_prefix_tokens, recipient_prefix_tokens):
    if SGLANG_SPLICE_NEIGHBOR:
        return neighbor_similarity(donor_prefix_tokens, recipient_prefix_tokens)
    a, b = set(donor_prefix_tokens), set(recipient_prefix_tokens)
    jac = len(a & b) / len(a | b) if a | b else 1.0
    if SGLANG_SPLICE_JACCARD_SHUFFLE:
        global _jaccard_pool
        if _jaccard_pool is None:
            _jaccard_pool = _load_jaccard_pool(SGLANG_SPLICE_JACCARD_SHUFFLE)
        h = hashlib.sha1(np.asarray(list(donor_prefix_tokens) + [-1]
                                    + list(recipient_prefix_tokens), dtype=np.int64).tobytes())
        jac = _jaccard_pool[int.from_bytes(h.digest()[:8], "little") % len(_jaccard_pool)]
    return jac


# Question position (SGLANG_SPLICE_QPOS=1, needs SGLANG_DAG_GRAM_INDEX=1):
# pick the request's budget bounds by whether its question sits before or
# after the reused paragraphs, read off the cache instead of the prompt text.
# tree.qpos_heads (tree_v2.cpp) checks every 16-token window of the request
# against the text earlier requests inserted, so private text -- the question,
# own unshared paragraphs -- shows as runs no window covers:
#   head = private run right after the shared template prefix
#   tail = private run right before the shared closing text
# head 0 -> question after; head <= SGLANG_SPLICE_QPOS_MAX_Q (48) -> question
# first; a longer head is a private paragraph, so the tail decides: <=
# SGLANG_SPLICE_QPOS_MAX_TAIL (18, the window straddling the last paragraph and
# the closing text) -> first, else after. Decided once per request, on its first
# scored splice; budgets from its own custom_params take precedence. Offline
# with exact windows: 93-94 of 96 right on mixed musique / hotpotqa / 2wiki.
# (An earlier version used the walk plan's reused runs and the donor's
# tree.ancestor_tokens: 72-73 of 96, because those runs start on block
# boundaries inside paragraphs and ancestor_tokens returns only the shared
# root prefix, not the donor's own context.)
SGLANG_SPLICE_QPOS = os.environ.get("SGLANG_SPLICE_QPOS", "0") == "1"
SGLANG_SPLICE_QPOS_MAX_Q = int(os.environ.get("SGLANG_SPLICE_QPOS_MAX_Q", "48"))
SGLANG_SPLICE_QPOS_MAX_TAIL = int(os.environ.get("SGLANG_SPLICE_QPOS_MAX_TAIL", "18"))
_QPOS_BOUNDS = {
    lay: tuple(None if os.environ.get(f"SGLANG_SPLICE_QPOS_{b}_{lay.upper()}") is None
               else float(os.environ[f"SGLANG_SPLICE_QPOS_{b}_{lay.upper()}"])
               for b in ("RMIN", "RMAX"))
    for lay in ("first", "after")
}


def qpos_register(req, tree):
    """SGLANG_SPLICE_QPOS: classify the request's layout once and register its
    budget bounds; returns the dump fields (None when off)."""
    if not SGLANG_SPLICE_QPOS:
        return None
    if getattr(req, "qpos", None) is not None:
        return req.qpos
    q_end = divergence_mod._REQ_QEND.get(req.rid)
    if q_end is not None:
        # the client said where its question ends: budget each splice by its
        # side (chunks after the question were cached under another question)
        divergence_mod._REQ_SPLIT[req.rid] = (q_end, _QPOS_BOUNDS["first"], _QPOS_BOUNDS["after"])
        req.qpos = {"qpos": "client", "qpos_qend": q_end}
        return req.qpos
    from sglang.srt.mem_cache.splice_timing import timed
    with timed("splice.qpos"):
        prefix, head, tail = tree.qpos_heads(list(req.origin_input_ids), 48)
    if head <= 0:
        layout = "after"
    elif head <= SGLANG_SPLICE_QPOS_MAX_Q:
        layout = "first"
    else:
        layout = "first" if tail <= SGLANG_SPLICE_QPOS_MAX_TAIL else "after"
    if req.rid not in divergence_mod._REQ_BUDGET:  # explicit custom_params win
        lo, hi = _QPOS_BOUNDS[layout]
        if lo is not None or hi is not None:
            divergence_mod._REQ_BUDGET[req.rid] = (lo, hi)
    req.qpos = {"qpos": layout, "qpos_prefix": prefix, "qpos_head": head, "qpos_tail": tail}
    return req.qpos


# Layer-limited repair (SGLANG_SPLICE_REPAIR_LAYERS=K, needs
# SGLANG_DAG_INPLACE_SHARE; default off): a chunk the question position sends
# to full recompute (QposFixed 1.0) is still prefilled in full, but in layers
# >= K its K/V is replaced by the donor's before attention
# (radix_attention._apply_layer_repair), so every later token sees fresh KV
# for it only in the first K layers. A quality test of "recompute only the
# early layers"; it saves no compute. req.layer_repair: [(q_off, donor_slots)],
# mapped to extend rows in ScheduleBatch.prepare_for_extend.
_rl = os.environ.get("SGLANG_SPLICE_REPAIR_LAYERS")
SGLANG_SPLICE_REPAIR_LAYERS = int(_rl) if _rl not in (None, "") else None


def _record_layer_repair(req, tree, node_id, node_off, q_off, length):
    """Keep the donor slots of a fully recomputed chunk for layer-limited
    repair; locks the donor node until the request finishes. True if recorded."""
    # checked here, not at import: benchmark_eval.py sets
    # SGLANG_DAG_INPLACE_SHARE after this module is first imported
    assert os.environ.get("SGLANG_DAG_INPLACE_SHARE", "0") == "1", \
        "SGLANG_SPLICE_REPAIR_LAYERS needs SGLANG_DAG_INPLACE_SHARE (donor K without RoPE)"
    lr = getattr(req, "layer_repair", None)
    if lr is None:
        lr = req.layer_repair = []
    if any(o == q_off for o, _ in lr):  # match_prefix re-runs every round
        return True
    try:
        slots = tree.node_device_indices(node_id)[node_off:node_off + length].long().clone()
    except (RuntimeError, IndexError):
        return False
    if slots.numel() != length:
        return False
    tree.lock_ref(node_id, True)
    req.splice_locked_nodes = getattr(req, "splice_locked_nodes", [])
    req.splice_locked_nodes.append(node_id)
    lr.append((q_off, slots))
    return True


# Junction score (SGLANG_SPLICE_JUNCTION=1: dumped on every scored splice as
# junction_d / junction_pool_d; SGLANG_SPLICE_JUNCTION_SCORE=1 also makes
# junction_d the budget score d). Compares the KV already cached right before
# the document on both sides of the splice -- the last
# SGLANG_SPLICE_JUNCTION_TOKENS tokens of the request's own context vs. those
# of the donor's DAG parent path (the context the document was cached under)
# -- at SGLANG_SPLICE_JUNCTION_LAYERS. V carries no RoPE, so the two compare
# at any offset; no tokens are recomputed.
SGLANG_SPLICE_JUNCTION = os.environ.get("SGLANG_SPLICE_JUNCTION", "0") == "1"
SGLANG_SPLICE_JUNCTION_SCORE = os.environ.get("SGLANG_SPLICE_JUNCTION_SCORE", "0") == "1"
SGLANG_SPLICE_JUNCTION_TOKENS = int(os.environ.get("SGLANG_SPLICE_JUNCTION_TOKENS", "64"))
_JUNCTION_LAYERS = os.environ.get("SGLANG_SPLICE_JUNCTION_LAYERS")  # e.g. "2,16,32"; default L/16, L/2, 3L/4


def junction_distance(tree, kvcache, node_id, recipient_slots):
    """(per-token d, pooled d) in [0, 1], or None when either side has no
    cached context (first splice, evicted ancestor). Per-token: mean cosine
    distance between the i-th-from-last tokens of the two contexts (order-
    and position-sensitive); pooled: cosine distance of the mean vectors
    (what the context is about). Each is 1 - cos, halved, averaged over layers."""
    if recipient_slots is None or tree is None or node_id is None:
        return None
    try:
        donor = tree.ancestor_device_indices(node_id, SGLANG_SPLICE_JUNCTION_TOKENS)
    except (RuntimeError, IndexError):
        return None
    n = min(int(donor.numel()), int(recipient_slots.numel()), SGLANG_SPLICE_JUNCTION_TOKENS)
    if n <= 0:
        return None
    num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
    layers = ([int(x) for x in _JUNCTION_LAYERS.split(",")] if _JUNCTION_LAYERS else
              sorted({max(1, num_layers // 16), num_layers // 2, 3 * num_layers // 4}))
    rec = recipient_slots[-n:].long()
    don = donor[-n:].to(rec.device, dtype=torch.long)
    tok_d, pool_d = [], []
    for layer in layers:
        v_buf = kvcache.get_value_buffer(layer)
        a = v_buf[rec].float().reshape(n, -1)
        b = v_buf[don].float().reshape(n, -1)
        tok_d.append((1 - torch.nn.functional.cosine_similarity(a, b, dim=1)).mean() / 2)
        pool_d.append((1 - torch.nn.functional.cosine_similarity(a.mean(0), b.mean(0), dim=0)) / 2)
    return float(torch.stack(tok_d).mean()), float(torch.stack(pool_d).mean())


# SGLANG_SPLICE_TREE_SIZE_DUMP=1: at every request finish, dump how many KV
# tokens the tree holds (record_tree_size) -- the memory side of keeping
# several versions, comparable across arms since the KV pool is preallocated
SGLANG_SPLICE_TREE_SIZE_DUMP = os.environ.get("SGLANG_SPLICE_TREE_SIZE_DUMP", "0") == "1"
# tokens hashed to key a document's versions (its first ones)
_VERSION_KEY_TOKENS = 64
# version key -> KV slots of the first token of each registered version, newest
# last; resolved to (node, offset) through the tree's slot ownership at use
_versions = {}
# SGLANG_DAG_VERSION_BACKGROUND=1 (default with SGLANG_DAG_VERSIONS): a request
# whose closest version is too far still splices it right away (no wait); the
# better version -- its own context + the document, computed in full -- is
# built later by a background request the scheduler starts only while the GPU
# is idle (Scheduler.maybe_launch_version_build). =0: the request computes
# the document itself, before its first token.
SGLANG_DAG_VERSION_BACKGROUND = os.environ.get("SGLANG_DAG_VERSION_BACKGROUND", "1") == "1"
from sglang.srt.constants import VERSION_BUILD_RID_PREFIX  # noqa: E402
_VERSION_BUILD_QUEUE_MAX = int(os.environ.get("SGLANG_DAG_VERSION_BUILD_QUEUE", "16"))
# A build runs as a chain of requests, each computing this many more document
# tokens on top of the previous piece's cached KV, so a request arriving
# mid-build waits for one short piece, not a whole document.
_VERSION_BUILD_CHUNK = int(os.environ.get("SGLANG_DAG_VERSION_BUILD_CHUNK", "256"))
# jobs: {"key", "ids": context + document, "doc_off", "done": document tokens built}
_version_builds = collections.deque()
_version_build_keys = set()            # builds queued or done, by content
_version_builds_inflight = set()       # rids of running build pieces
_version_build_final = {}              # last piece's rid -> (doc_off, doc_len)
# chunk content hash -> [per-unit mean deviation list, unit size, d]
_xver_profiles = {}
if SGLANG_SPLICE_XVER_PROFILE_PATH and os.path.exists(SGLANG_SPLICE_XVER_PROFILE_PATH):
    with open(SGLANG_SPLICE_XVER_PROFILE_PATH) as _f:
        _xver_profiles = json.load(_f)
# content hash of one profile unit's tokens -> [profile key, unit index], so a
# span that is only part of a calibrated chunk (a node split, a mid-node
# splice) still finds its slice of the profile; saved next to the profiles
_xver_blocks = {}
if SGLANG_SPLICE_XVER_PROFILE_PATH and os.path.exists(SGLANG_SPLICE_XVER_PROFILE_PATH + ".blocks"):
    with open(SGLANG_SPLICE_XVER_PROFILE_PATH + ".blocks") as _f:
        _xver_blocks = json.load(_f)
# upper bound on reused gap spans per spliced span (keeps the attention plan
# small); beyond it the shortest KEEP runs are recomputed instead
SGLANG_SPLICE_MAX_KEEP_ISLANDS = int(os.environ.get("SGLANG_SPLICE_MAX_KEEP_ISLANDS", "8"))
# Same env var and default as schedule_batch.py's MIN_REUSE (Phase B's
# walk_plan/splice_fold_contiguous gate) -- re-parsed here rather than
# imported from schedule_batch.py to avoid a circular import (that module
# imports from this package's radix_cache_cpp.py, which imports this file).
# Used by radix_cache_cpp.py's _score_and_trim_dag_merge (Phase A) to apply
# the same profitability gate Phase B already has: Phase A's tree_walk_dag
# has no min_reuse_len parameter, so without this, a 1-token DAG-chained
# match paid the exact same GPU-gather+score+.cpu()-sync cost as one long
# enough to be worth splicing.
SGLANG_SPLICE_MIN_REUSE = int(os.environ.get("SGLANG_SPLICE_MIN_REUSE", "128"))
# Ablation control (Experiment 1b/3a): threaded as skip_dag_hop into
# tree_walk_dag itself (tree_v2_impl.h) via RadixTree.match_prefix/walk_plan,
# so the C++ walk never takes a dag merge-edge hop at all -- both Phase A's
# match (radix_cache_cpp.py's match_prefix) AND Phase B's own planner
# (walk_plan/find_gap_spans below, which internally re-runs tree_walk_dag to
# find its own search start) see an ordinary trie miss at the would-be merge
# point. This is required: an earlier Python-only attempt that discarded
# only Phase A's result left Phase B's planner still silently excluding that
# span (it computes its own "already handled" boundary via the same
# unmodified tree_walk_dag call), so nothing picked it up at all -- a
# collapse to ~0 splice events, not the intended content-hash-only fallback.
# With skip_dag_hop threaded through both call sites, Phase B's anchor-hash
# pass becomes the only path that can find the mid-prompt donor, still
# handed to the same unchanged divergence-guided _score_and_trim -- isolates
# the DAG's contribution over "any infix reuse."
SGLANG_SPLICE_DISABLE_DAG_MERGE = (
    os.environ.get("SGLANG_SPLICE_DISABLE_DAG_MERGE", "0") == "1"
)
# Stronger ablation control (Experiment 3a): a standard radix tree plus a
# content-hash index, with divergence-guided repair kept. Implies
# SGLANG_SPLICE_DISABLE_DAG_MERGE (no merge-edge hops on read) AND a plain
# radix-tree insert (no insert-time merge edges, no content-index-driven node
# splitting). SGLANG_SPLICE_DISABLE_DAG_MERGE alone only skips the read-side
# hop, so the tree was still DAG-built: at page_size=1 every pre-warmed
# document was split into ~1,400 one-to-five-token nodes, and Phase B's
# content-hash pass (whose reuse spans cannot cross a node boundary) matched
# only 4/32 documents -- a crippled baseline, not "infix reuse via a content
# index". With plain inserts each document is one node and the same content
# index finds it wherever it sits in the prompt.
SGLANG_SPLICE_CONTENT_INDEX_ONLY = (
    os.environ.get("SGLANG_SPLICE_CONTENT_INDEX_ONLY", "0") == "1"
)
# Hybrid (DAG + content index): keep the full DAG read path (merge-edge hops,
# lookup-time merges) but store every inserted suffix as ONE node (plain
# insert) instead of the DAG's index-driven splitting. Fixes the fragmentation
# that made Phase B's content-hash pass unable to match documents, so it now
# works as a fallback whenever the DAG's own single-block lookup misses.
# Implied by SGLANG_SPLICE_CONTENT_INDEX_ONLY (which also skips DAG hops).
SGLANG_SPLICE_PLAIN_INSERT = (
    os.environ.get("SGLANG_SPLICE_PLAIN_INSERT", "0") == "1"
)


_DONOR_TAG_FN = None  # set by RadixCacheCpp under SGLANG_DAG_TAG_DEBUG=1

# Per-request reused (kept) span tokens. `cached_tokens` only counts the
# matched prefix; mid-prompt splices are reported separately as
# meta_info["spliced_tokens"] (scheduler_output_processor_mixin). Same rule as
# benchmark_eval.compute_kept_span_tokens_by_rid: one entry per (donor, q_off)
# span, the last record wins (match_prefix re-runs every scheduling round),
# kept = n_chunk - recomputed.
_NON_SPLICE_PATHS = ("version_pick", "version_store", "xver_measure", "tree_size")
_SPLICED = {}


def _note_spliced(rid, node_id, q_off, n_chunk, n_front, n_back, n_rec, n_keep, path):
    if path in _NON_SPLICE_PATHS or rid is None:
        return
    if n_keep is not None:
        kept = int(n_keep)
    else:
        kept = int(n_chunk) - int(n_front or 0) - int(n_back or 0) - int(n_rec or 0)
    _SPLICED.setdefault(str(rid), {})[(int(node_id), int(q_off))] = (int(q_off), int(n_chunk), max(0, kept))


def spliced_tokens(rid, cached_prefix=0, pop=False):
    """Kept span tokens beyond the request's cached prefix [0, cached_prefix):
    a span the fold path merged into the prefix is already in cached_tokens,
    so only its part past the prefix counts (kept tokens are taken to be the
    span's tail, after any front repair)."""
    d = _SPLICED.pop(str(rid), None) if pop else _SPLICED.get(str(rid))
    if not d:
        return 0
    tot = 0
    for q_off, n_chunk, kept in d.values():
        lo, hi = q_off + n_chunk - kept, q_off + n_chunk
        tot += max(0, hi - max(lo, int(cached_prefix)))
    return tot


def _dump_jsonl(rid, node_id, q_off, n_chunk, score, r, n_recompute, selector_name,
                n_front_applied=None, n_back_applied=None,
                n_islands=None, n_recompute_applied=None, n_keep_applied=None,
                path=None, extra=None):
    """score=None marks a spliced span that was never scored or repaired
    (e.g. a non-last segment of a Phase-A DAG chain, or one under the
    MIN_REUSE gate) -- still dumped so per-request splice counts are real."""
    _note_spliced(rid, node_id, q_off, n_chunk, n_front_applied, n_back_applied,
                  n_recompute_applied, n_keep_applied, path)
    if not SGLANG_SPLICE_DUMP_JSONL:
        return
    rec = {
        "rid": rid,
        "path": path,
        "donor_id": int(node_id),
        "q_off": int(q_off),
        "lca_len": score.lca_len if score is not None else None,
        "d_struct": round(score.d_struct, 4) if score is not None else None,
        "d_repr": round(score.d_repr, 4) if score is not None else None,
        "d": round(score.d, 4) if score is not None else None,
        "r": round(r, 4) if r is not None else None,
        "n_chunk": int(n_chunk),
        # n_recompute is the pre-selector BUDGET (BoundaryBandSelector's
        # input), NOT what actually gets trimmed -- FRONT_WEIGHT (2.0) >
        # BACK_WEIGHT (1.0) means most of this budget lands on front-band
        # positions that get discarded whenever front_trimmable=False (both
        # call sites of this function). n_front_applied/n_back_applied are
        # the real, post-selector counts that get returned/applied; use
        # those for any analysis of actual recompute cost, not n_recompute.
        "n_recompute": int(n_recompute) if n_recompute is not None else None,
        "n_front_applied": int(n_front_applied) if n_front_applied is not None else None,
        "n_back_applied": int(n_back_applied) if n_back_applied is not None else None,
        # scatter-recompute (_score_and_partition) records instead populate
        # these three -- n_recompute_applied+n_keep_applied == n_chunk.
        "n_islands": int(n_islands) if n_islands is not None else None,
        "n_recompute_applied": int(n_recompute_applied) if n_recompute_applied is not None else None,
        "n_keep_applied": int(n_keep_applied) if n_keep_applied is not None else None,
        "selector": selector_name,
    }
    if extra:
        rec.update(extra)
    if _DONOR_TAG_FN is not None:  # SGLANG_DAG_TAG_DEBUG: the donor node's request
        try:
            rec["donor_tag"] = int(_DONOR_TAG_FN(node_id))
        except Exception:
            rec["donor_tag"] = None
    try:
        with open(SGLANG_SPLICE_DUMP_JSONL, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:
        print(f"[SPLICE-DUMP-FAIL] {e}", flush=True)


def _score_and_trim(req, tree, kvcache, node_id, q_off, length, page_size, front_trimmable,
                     node_off=0):
    """Divergence-score a REUSE run and return (n_front, n_back): page-aligned
    token counts to trim off the front/back of the run before folding it, so
    the trimmed edges fall through as ordinary COMPUTE under the recipient's
    real context. Returns (0, 0) if divergence-guided recompute is disabled
    or the computed budget is zero (today's fold-only behavior, unchanged).

    donor_prefix_tokens now comes from tree.ancestor_tokens(node_id) -- the
    TODO(ancestor-walk-binding) gap in divergence.py's module docstring is
    closed by RadixTree::ancestor_tokens (tree_v2.cpp), which walks the
    donor node's real parent chain up to root. For a standalone-ingested
    RAG document (no real preceding context: the document was inserted by
    its own zero-context prefill), this correctly comes back [] and
    d_struct is exactly 1.0, same as before -- the fix only changes
    behavior for donor nodes that DO have a real ancestor chain, e.g. a
    node reached via a live concurrent request's own prefix rather than a
    pre-ingested document (see concurrent_eval_NEW.py's shared-live-prefix
    workload, which is the first scenario that actually exercises this).

    d_repr still carries the RAG-document case's signal (d_struct=1.0
    there, so w_struct should stay 0 for that workload -- see
    combined_divergence): we compare the recipient's OWN already-computed
    K-vectors for the tokens immediately preceding the splice (real
    context, real KV, already in the pool by the time this fold/gap-fold
    call runs) against the donor DOCUMENT's own opening K-vectors (computed
    with no preceding context at all, node_off=0..N). Large divergence
    between "no context" and "the recipient's actual context" is exactly
    the signal the spec's d_repr wants -- this is a reinterpretation forced
    by the RAG pivot (no real ancestor prefix exists to compare there), not
    the original concurrent-request design, but it is a real, measured KV
    comparison, not a placeholder.

    front_trimmable=False for the leading-edge fold: that path only ever
    extends req.prefix_indices by a contiguous append starting exactly at
    the current cursor, so it cannot skip-then-resume within a single run
    without the gap-fold's scatter/3-way-split machinery. Only the leading-
    edge fold's BACK band can be trimmed (fold less, stop earlier); the gap
    -fold path (front_trimmable=True) already has the machinery for both.
    """
    if not SGLANG_SPLICE_DIVERGENCE_ENABLE:
        return 0, 0

    donor_prefix_tokens = []
    recipient_prefix_tokens = req.fill_ids[:q_off]

    donor_suffix_keys = None
    recipient_suffix_keys = None
    donor_chunk_keys = None
    donor_evicted = False
    try:
        # Real ancestor-path tokens (see this function's own docstring above
        # and tree_v2.cpp's ancestor_tokens). Kept inside this try: it walks
        # live tree structures the same way node_device_indices below does,
        # so an eviction race here should be treated the same as one there.
        donor_prefix_tokens = tree.ancestor_tokens(
            node_id, divergence_mod.MAX_COMPARE_TOKENS)
        num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
        probe_layer = divergence_mod.resolve_probe_layer(num_layers)
        probe_n = min(divergence_mod.MAX_REPR_TOKENS, length, len(req.prefix_indices))
        if probe_n > 0:
            k_buf = kvcache.get_key_buffer(probe_layer)
            recipient_slots = req.prefix_indices[-probe_n:].long()
            recipient_suffix_keys = k_buf[recipient_slots]
            donor_slots = tree.node_device_indices(node_id)[:probe_n].long()
            donor_suffix_keys = k_buf[donor_slots]
            # The actual spliced chunk's own K-vectors (node_off:node_off+length),
            # distinct from donor_suffix_keys above (always the donor's opening
            # tokens, a context-free reference for d_repr) -- only used by
            # content-aware selectors (FrequencySelector); None is fine for
            # BoundaryBandSelector, which ignores it.
            chunk_slots = tree.node_device_indices(node_id)[
                node_off:node_off + length].long()
            if chunk_slots.numel() == length:
                donor_chunk_keys = k_buf[chunk_slots]
    except (RuntimeError, IndexError):
        donor_evicted = True

    score = divergence_mod.score_splice(
        donor_prefix_tokens, recipient_prefix_tokens,
        donor_suffix_keys=donor_suffix_keys,
        recipient_suffix_keys=recipient_suffix_keys,
        donor_evicted=donor_evicted,
        n_chunk=length,
    )
    extra = None
    if SGLANG_SPLICE_CTX_JACCARD:  # same override as radix_cache_cpp's DAG-merge path
        jac = ctx_jaccard(donor_prefix_tokens, recipient_prefix_tokens)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jaccard_d(jac),
                                               score.lca_len, score.d_repr_skipped_evicted)
        extra = {"ctx_jaccard": round(jac, 5)}
    if SGLANG_SPLICE_JUNCTION or SGLANG_SPLICE_JUNCTION_SCORE:
        # recipient context = its last computed tokens (exact for the fold
        # path; for a mid-round gap the tokens just before q_off are not
        # computed yet, so this is the context up to the round's cursor)
        jd = junction_distance(tree, kvcache, node_id, req.prefix_indices)
        if jd is not None:
            extra = {**(extra or {}), "junction_d": round(jd[0], 5),
                     "junction_pool_d": round(jd[1], 5)}
            if SGLANG_SPLICE_JUNCTION_SCORE:
                score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jd[0],
                                                       score.lca_len, score.d_repr_skipped_evicted)
    qp = qpos_register(req, tree)
    if qp is not None:
        extra = {**(extra or {}), **qp}
    r, n_recompute = divergence_mod.recompute_budget(score.d, length, rid=req.rid, q_off=q_off, node_id=node_id)
    if SGLANG_SPLICE_REPAIR_EVERY_SPLICE:
        n_recompute = max(n_recompute, 1)
    if n_recompute <= 0:
        if extra is not None:  # keep zero-budget splices' scores in the dump
            _dump_jsonl(req.rid, node_id, q_off, length, score, r, n_recompute, "none",
                        n_front_applied=0, n_back_applied=0,
                        path="gap" if front_trimmable else "fold", extra=extra)
        return 0, 0

    if SGLANG_SPLICE_PROFILE_SELECT:  # same placement as the DAG-merge path
        n_front_raw, n_back_raw, sel_name = profile_split(
            req.fill_ids[q_off:q_off + length], n_recompute, front_trimmable)
    else:
        meta = divergence_mod.SpliceChunkMeta(n_chunk=length, donor_id=node_id,
                                               recipient_id=req.rid,
                                               donor_chunk_keys=donor_chunk_keys)
        selector = divergence_mod.resolve_selector()
        sel_name = type(selector).__name__
        idx = selector.select(meta, n_recompute).tolist()
        if not idx and not SGLANG_SPLICE_REPAIR_EVERY_SPLICE:
            return 0, 0

        # BoundaryBandSelector's output is always <= two edge-anchored contiguous
        # runs (convex score function -> convex superlevel set): a leading run
        # [0, k) and/or a trailing run [length-m, length). Recover k and m.
        n_front_raw = 0
        i = 0
        while i < len(idx) and idx[i] == i:
            n_front_raw += 1
            i += 1
        n_back_raw = len(idx) - i

    # round UP to a page multiple: never trim less than the selector asked
    # for, since q_off/length are already page-aligned by the caller and
    # the remaining folded span must stay page-aligned too.
    def _ceil_page(n):
        return -(-n // page_size) * page_size

    n_front = _ceil_page(n_front_raw) if front_trimmable else 0
    n_back = _ceil_page(n_back_raw)
    if SGLANG_SPLICE_REPAIR_EVERY_SPLICE and n_front + n_back == 0:
        n_back = _ceil_page(n_recompute)
    if n_front + n_back >= length:
        n_front, n_back = (length, 0) if front_trimmable else (0, length)

    _dump_jsonl(req.rid, node_id, q_off, length, score, r, n_recompute,
                sel_name, n_front_applied=n_front, n_back_applied=n_back,
                path="gap" if front_trimmable else "fold", extra=extra)
    return n_front, n_back


def _interior_recompute_units(idx, length, page_size, n_recompute):
    """SGLANG_SPLICE_INTERIOR_REPAIR's block choice: which chunk-local ranges
    to recompute, as a per-unit bool list plus the unit size. Units are
    SGLANG_SPLICE_REPAIR_BLOCK tokens (a page multiple); the units holding
    the most selector picks win until n_recompute tokens are covered, ties to
    the earlier unit. Recomputing whole blocks instead of the scattered
    single tokens a content selector returns keeps the island count -- and
    so the gap spans -- small while realized recompute stays ~n_recompute."""
    unit = max(page_size, SGLANG_SPLICE_REPAIR_BLOCK // page_size * page_size)
    n_units = -(-length // unit)
    votes = [0] * n_units
    for i in idx:
        if 0 <= i < length:
            votes[i // unit] += 1
    chosen = [False] * n_units
    covered = 0
    for u in sorted(range(n_units), key=lambda u: (-votes[u], u)):
        if covered >= n_recompute or votes[u] == 0:
            break
        chosen[u] = True
        covered += min(unit, length - u * unit)
    return chosen, unit


def _xver_key(tokens):
    """Content hash, stable across processes (unlike hash()) so saved
    profiles match on reload."""
    return hashlib.blake2b(np.asarray(tokens, dtype=np.int64).tobytes(),
                           digest_size=16).hexdigest()


# Profile-guided end-trim (SGLANG_SPLICE_PROFILE_SELECT=1): arm D's DAG-merge
# trim spends its whole n_recompute budget, split between the document's
# opening (needs SGLANG_SPLICE_FRONT_REPAIR) and its end where the chunk's
# stored drift profile (_xver_profiles, see record_xver_profiles) says the
# most deviation is -- instead of BoundaryBandSelector's fixed 2:1 bands, whose
# opening share the end-only trim drops. No profile with front repair on: the
# whole budget goes to the opening. Otherwise without front repair: the whole
# budget comes off the end.
SGLANG_SPLICE_PROFILE_SELECT = os.environ.get("SGLANG_SPLICE_PROFILE_SELECT", "0") == "1"


def _profile_weights(tokens):
    """Per-token drift weights for a spliced span from the stored profiles, or
    None. Exact match on the whole span first; otherwise find the span's
    offset inside a calibrated chunk through one unit-long block of its
    tokens (_xver_blocks) and take that slice (zeros past the chunk's end)."""
    tokens = list(tokens)
    length = len(tokens)
    prof = _xver_profiles.get(_xver_key(tokens))
    if prof is not None:
        w = np.repeat(np.asarray(prof[0], dtype=np.float64), prof[1])[:length]
        return np.pad(w, (0, length - len(w)))
    if not _xver_blocks:
        return None
    unit = max(1, SGLANG_SPLICE_REPAIR_BLOCK)
    for i in range(length - unit + 1):  # first hit wins, usually within one unit
        hit = _xver_blocks.get(_xver_key(tokens[i:i + unit]))
        if hit is None or hit[0] not in _xver_profiles:
            continue
        devs, p_unit = _xver_profiles[hit[0]][0], _xver_profiles[hit[0]][1]
        full = np.repeat(np.asarray(devs, dtype=np.float64), p_unit)
        start = hit[1] * p_unit - i  # profile position of span token 0
        w = np.zeros(length)
        lo, hi = max(0, -start), min(length, len(full) - start)
        if hi > lo:
            w[lo:hi] = full[start + lo:start + hi]
        return w
    return None


def profile_split(tokens, n_recompute, front_trimmable):
    """(n_front, n_back, selector name) with n_front + n_back = n_recompute,
    for the spliced span whose token ids are `tokens`."""
    length = len(tokens)
    n_recompute = min(n_recompute, length)
    w = _profile_weights(tokens)
    if w is None:
        if front_trimmable and SGLANG_SPLICE_FRONT_REPAIR:
            # no profile: the whole score-sized budget goes to the opening
            return n_recompute, 0, "ProfileSplit(no-profile,front)"
        return 0, n_recompute, "ProfileSplit(no-profile)"
    if not front_trimmable:
        return 0, n_recompute, "ProfileSplit(end-only)"
    c = np.concatenate([[0.0], np.cumsum(w)])
    a = np.arange(n_recompute + 1)
    covered = c[a] + (c[length] - c[length - (n_recompute - a)])  # opening a + last n-a
    n_front = int(a[np.argmax(covered)])
    return n_front, n_recompute - n_front, "ProfileSplit"


def _save_xver_profiles():
    if not SGLANG_SPLICE_XVER_PROFILE_PATH:
        return
    try:
        from sglang.srt.distributed import get_tensor_model_parallel_rank
        if get_tensor_model_parallel_rank() != 0:
            return  # every rank holds the same profiles; one writer
    except Exception:
        pass
    for path, obj in ((SGLANG_SPLICE_XVER_PROFILE_PATH, _xver_profiles),
                      (SGLANG_SPLICE_XVER_PROFILE_PATH + ".blocks", _xver_blocks)):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)


def _ranked_units(weights, unit, length, n_recompute):
    """The highest-weight units until n_recompute tokens are covered, ties to
    the earlier unit. Same (chosen, unit) shape as _interior_recompute_units."""
    chosen = [False] * len(weights)
    covered = 0
    for u in sorted(range(len(weights)), key=lambda u: (-weights[u], u)):
        if covered >= n_recompute:
            break
        chosen[u] = True
        covered += min(unit, length - u * unit)
    return chosen, unit


# SGLANG_SPLICE_QUESTION_BLOCKS=1 (with interior repair): spend the budget on
# the repair blocks that hold the question's tokens -- the last
# SGLANG_SPLICE_QUESTION_TAIL prompt tokens, each weighted 1 / its count in the
# whole prompt, so instruction boilerplate and common words barely count. The
# first SGLANG_SPLICE_FRONT_FLOOR_BLOCKS blocks of every segment are recomputed
# first: always (SGLANG_SPLICE_FRONT_FLOOR_MODE=always, default), or only when
# no block of the segment shares a question token (=fallback), so that the
# overlap alone can also choose tail-only or middle+tail. Chosen blocks can sit
# anywhere: front, middle, tail, or a mix.
SGLANG_SPLICE_QUESTION_BLOCKS = os.environ.get("SGLANG_SPLICE_QUESTION_BLOCKS", "0") == "1"
SGLANG_SPLICE_QUESTION_TAIL = int(os.environ.get("SGLANG_SPLICE_QUESTION_TAIL", "96"))
SGLANG_SPLICE_FRONT_FLOOR_BLOCKS = int(os.environ.get("SGLANG_SPLICE_FRONT_FLOOR_BLOCKS", "1"))
SGLANG_SPLICE_FRONT_FLOOR_MODE = os.environ.get("SGLANG_SPLICE_FRONT_FLOOR_MODE", "always")
assert SGLANG_SPLICE_FRONT_FLOOR_MODE in ("always", "fallback"), SGLANG_SPLICE_FRONT_FLOOR_MODE
# SGLANG_SPLICE_EXACT_BUDGET=1: the ranked blocks only decide WHERE; exactly the
# score's n_recompute tokens are recomputed (rounded to the KV page), taken from
# the start of each chosen block in rank order, the last one cut short. The
# floor is then the segment's first SGLANG_SPLICE_FRONT_FLOOR_TOKENS tokens, not
# whole blocks. Whole-block selection rounded the Jaccard budget up from 23.7%
# to 44.2% on 2wiki (90% for a request split into short segments).
SGLANG_SPLICE_EXACT_BUDGET = os.environ.get("SGLANG_SPLICE_EXACT_BUDGET", "0") == "1"
SGLANG_SPLICE_FRONT_FLOOR_TOKENS = int(os.environ.get("SGLANG_SPLICE_FRONT_FLOOR_TOKENS", "16"))


def _question_units(req, q_off, length, unit):
    """(per-unit question-overlap weights, floor?) for
    SGLANG_SPLICE_QUESTION_BLOCKS; floor: the segment's front gets the floor."""
    prompt = list(req.origin_input_ids)
    tail_start = max(q_off + length, len(prompt) - SGLANG_SPLICE_QUESTION_TAIL)
    counts = collections.Counter(prompt)
    q = {t: 1.0 / counts[t] for t in set(prompt[tail_start:])}
    span = prompt[q_off:q_off + length]
    w = [sum(q.get(t, 0.0) for t in span[u * unit:(u + 1) * unit])
         for u in range(-(-length // unit))]
    return w, SGLANG_SPLICE_FRONT_FLOOR_MODE == "always" or not any(w)


def _exact_units(weights, unit, length, n_recompute, page_size, floor):
    """SGLANG_SPLICE_EXACT_BUDGET: per-page recompute marks covering exactly
    n_recompute tokens (page-rounded): the floor first (the segment's first
    SGLANG_SPLICE_FRONT_FLOOR_TOKENS), then the start of each block in weight
    order (ties to the earlier block), the last one cut short. Same
    (marks, page_size) shape as _ranked_units."""
    marks = [False] * -(-length // page_size)
    left = -(-n_recompute // page_size) * page_size

    def take(a, b):  # mark up to `left` not-yet-marked tokens of [a, b)
        nonlocal left
        for t in range(a, b, page_size):
            if left <= 0:
                return
            if not marks[t // page_size]:
                marks[t // page_size] = True
                left -= page_size

    if floor:
        take(0, min(length, SGLANG_SPLICE_FRONT_FLOOR_TOKENS))
    for u in sorted(range(len(weights)), key=lambda u: (-weights[u], u)):
        if left <= 0:
            break
        take(u * unit, min(length, (u + 1) * unit))
    return marks, page_size


def _attention_units(req, q_off, length, unit):
    """Per-unit question attention for SGLANG_SPLICE_BLOCK_WEIGHTS, or None
    when the file has no entry for this request."""
    att = _block_weights.get(str(req.rid).split("-", 1)[-1])
    if att is None or q_off + length > len(att):
        return None
    span = att[q_off:q_off + length]
    return [sum(span[u * unit:(u + 1) * unit]) for u in range(-(-length // unit))]


def record_xver_profiles(req, kv_indices, tree, kvcache):
    """Build a profile for each chunk this request recomputed in full as an
    SGLANG_SPLICE_XVER calibration (req.xver_pending, set by
    _score_and_partition). kv_indices: the request's slots by position, read
    before cache_finished_req frees or hands them to the tree."""
    pending = getattr(req, "xver_pending", None)
    req.xver_pending = None
    if not pending:
        return
    n_before = len(_xver_profiles)
    num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
    v_buf = kvcache.get_value_buffer(divergence_mod.resolve_probe_layer(num_layers))
    for key, node_id, node_off, q_off, length, unit in pending:
        if q_off + length > kv_indices.numel():
            continue
        if key in _xver_profiles and not SGLANG_SPLICE_VERSION_STUDY:
            continue
        try:
            if tree.node_tokens(node_id)[node_off:node_off + length] != \
                    req.fill_ids[q_off:q_off + length]:
                continue  # donor split/evicted since the calibration was planned
            donor = tree.node_device_indices(node_id)[node_off:node_off + length].long()
        except RuntimeError:
            continue
        if donor.numel() != length:
            continue
        fresh = kv_indices[q_off:q_off + length].to(donor.device, dtype=torch.long)
        v_new = v_buf[fresh].float().reshape(length, -1)
        v_old = v_buf[donor].float().reshape(length, -1)
        # per-token squared norms; summed across ranks under TP (each rank holds
        # a head slice), or ranks would build different profiles and diverge
        sq = torch.stack([(v_new - v_old).pow(2).sum(1), v_old.pow(2).sum(1)])
        if divergence_mod._tp_world_size() > 1:
            sq = divergence_mod._tp_all_reduce_sum(sq)
        dev = (sq[0].sqrt() / sq[1].sqrt().clamp_min(1e-6)).clamp(max=1.0).cpu()
        n_units = -(-length // unit)
        devs = [float(dev[u * unit:(u + 1) * unit].mean()) for u in range(n_units)]
        if SGLANG_SPLICE_VERSION_STUDY:
            _dump_jsonl(req.rid, node_id, q_off, length, None, None, None, "XVerMeasure",
                        path="xver_measure",
                        extra={"xver_d": round(float(dev.mean()), 5),
                               "xver_units": [round(x, 4) for x in devs]})
            continue
        if len(_xver_profiles) >= SGLANG_SPLICE_XVER_MAX_PROFILES:
            _xver_profiles.pop(next(iter(_xver_profiles)))
        _xver_profiles[key] = [devs, unit, float(dev.mean())]
        toks = req.fill_ids[q_off:q_off + length]
        for u in range(length // unit):  # full units only
            _xver_blocks[_xver_key(toks[u * unit:(u + 1) * unit])] = [key, u]
    if len(_xver_profiles) != n_before:
        _save_xver_profiles()


def _cap_keep_islands(partition, max_keep):
    """Recompute the shortest non-leading KEEP runs until at most max_keep
    remain (the leading one stays in the prefix and costs no gap)."""
    def merged(parts):
        out = []
        for kind, off, ln in parts:
            if out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1], out[-1][2] + ln)
            else:
                out.append((kind, off, ln))
        return out

    parts = merged(partition)
    while True:
        gaps = [i for i, (k, _, _) in enumerate(parts) if k == "KEEP" and i > 0]
        if len(gaps) <= max_keep:
            return parts
        i = min(gaps, key=lambda i: parts[i][2])
        parts[i] = ("RECOMPUTE", parts[i][1], parts[i][2])
        parts = merged(parts)


def partition_to_gaps(partition, node_id, node_off, q_off):
    """Split an interior-repair partition into (leading KEEP length, gap
    list). The leading KEEP run (if the span starts with one) is contiguous
    with the prefix and is reused exactly as before; each later KEEP run is
    a (q_off, length, node_id, node_off) gap for req.front_repair_gaps."""
    lead = partition[0][2] if partition and partition[0][0] == "KEEP" else 0
    gaps = [(off, ln, node_id, node_off + (off - q_off))
            for i, (kind, off, ln) in enumerate(partition)
            if kind == "KEEP" and not (i == 0 and lead)]
    return lead, gaps


def _context_distance(tree, kvcache, node_id, ref_slots, node_off=0):
    """d_ctx: how far the context this donor version was computed under is
    from the recipient's -- cosine distance of the two contexts' mean
    probe-layer V over their last SGLANG_SPLICE_CTX_TOKENS tokens. V carries
    no RoPE, so contexts of different lengths compare as-is. Unlike d_repr
    (recipient context vs the donor's own opening tokens) this compares
    context with context, so it can rank several versions of one document.
    The version's context is the donor node's ancestors plus its own tokens
    before node_off. None when either side has no context (e.g. a document
    cached with nothing before it)."""
    if ref_slots is None or len(ref_slots) == 0:
        return None
    try:
        parts = []
        anc = tree.ancestor_tokens(node_id, divergence_mod.MAX_COMPARE_TOKENS)
        if anc:
            # the ancestors are a plain trie path ending at a node boundary,
            # so this walk returns exactly their slots and splits nothing
            vec = tree.match_prefix(anc, True)[0]
            anc_slots = torch.cat([t.reshape(-1) for t in vec]) if vec else None
            if anc_slots is None or anc_slots.numel() != len(anc):
                return None
            parts.append(anc_slots)
        if node_off > 0:
            parts.append(tree.node_device_indices(node_id)[:node_off].reshape(-1))
        if not parts:
            return None
        ctx = torch.cat([p.to(parts[-1].device) for p in parts])
    except (RuntimeError, IndexError):
        return None
    num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
    v_buf = kvcache.get_value_buffer(divergence_mod.resolve_probe_layer(num_layers))
    n = SGLANG_SPLICE_CTX_TOKENS
    d_ctx, _ = divergence_mod.compute_d_repr(
        v_buf[ctx[-n:].to(v_buf.device, dtype=torch.long)],
        v_buf[ref_slots[-n:].to(v_buf.device, dtype=torch.long)])
    return d_ctx


def _version_key(tokens):
    return _xver_key(tokens[:_VERSION_KEY_TOKENS])


def _pick_version(req, tree, kvcache, node_id, node_off, q_off, length, page_size,
                  ref_slots=None):
    """SGLANG_DAG_VERSIONS: which cached version of the document at
    [q_off, q_off+length) to reuse. Candidates: the walk's own donor plus every
    registered version still holding (nearly) the whole span. Returns
    (node_id, node_off, length) of the lowest-d_ctx one -- length shrinks to
    what that version covers -- or None to compute the span instead (no
    candidate within SGLANG_DAG_VERSION_MAX_DCTX), which also queues the
    request's own result to be registered as a new version at finish.
    ref_slots: the recipient's context KV slots (default its prefix_indices).
    The choice is kept per request, so a chunked request re-matched every
    round keeps the version it started with."""
    chosen = getattr(req, "version_choice", None)
    if chosen is None:
        chosen = req.version_choice = {}
    if q_off in chosen:
        c = chosen[q_off]
        if c is None:
            return None
        nid, off, n = c
        try:
            if tree.node_tokens(nid)[off:off + n] == req.fill_ids[q_off:q_off + n]:
                return nid, off, min(n, length)
        except RuntimeError:
            pass  # that version is gone; choose again
    span = req.fill_ids[q_off:q_off + length]
    cands = [(node_id, node_off, length)]
    for slot in _versions.get(_version_key(span), []):
        nid, off = tree.slot_owner_of(slot)
        if nid == 0 or (nid, off) == (node_id, node_off):
            continue
        try:
            toks = tree.node_tokens(nid)[off:off + length]
        except RuntimeError:
            continue
        n = 0
        while n < len(toks) and toks[n] == span[n]:
            n += 1
        n = n // page_size * page_size
        if n >= 0.9 * length:  # covers essentially the whole document
            cands.append((nid, off, n))
    if ref_slots is None:
        ref_slots = req.prefix_indices[:q_off]
    scored = []
    for nid, off, n in cands:
        d = _context_distance(tree, kvcache, nid, ref_slots, node_off=off)
        scored.append((float("inf") if d is None else d, nid, off, n))
    best = min(scored, key=lambda s: s[0])
    too_far = best[0] > SGLANG_DAG_VERSION_MAX_DCTX
    # a background build computes its document whatever the versions say
    build = str(req.rid).startswith(VERSION_BUILD_RID_PREFIX)
    recompute = build or (too_far and not SGLANG_DAG_VERSION_BACKGROUND)
    queued = too_far and not recompute and _queue_version_build(
        req.fill_ids[:q_off + length], q_off)
    _dump_jsonl(req.rid, best[1], q_off, length, None, None, None, "VersionPick",
                path="version_pick",
                extra={"n_versions": len(cands),
                       "d_ctx": None if best[0] == float("inf") else round(best[0], 5),
                       "picked_walk_donor": best[1] == node_id and best[2] == node_off,
                       "recompute": recompute, "too_far": too_far,
                       "build_queued": queued, "tree_tokens": int(tree.total_size())})
    if recompute:
        req.version_recompute_until = max(getattr(req, "version_recompute_until", 0),
                                          q_off + length)
        if not build:  # a build registers its whole document after its last piece
            pending = getattr(req, "version_pending", None) or []
            if all(p[0] != q_off for p in pending):
                pending.append((q_off, length))
            req.version_pending = pending
        chosen[q_off] = None
        return None
    chosen[q_off] = (best[1], best[2], best[3])
    return best[1], best[2], best[3]


def _queue_version_build(token_ids, doc_off):
    """Queue a background build of this context + document, the document
    starting at doc_off (once per content, bounded queue). Returns whether it
    was queued."""
    key = _xver_key(token_ids)
    if key in _version_build_keys or len(_version_builds) >= _VERSION_BUILD_QUEUE_MAX:
        return False
    _version_build_keys.add(key)
    _version_builds.append({"key": key, "ids": list(token_ids), "doc_off": doc_off, "done": 0})
    return True


def reset_versions():
    """Cache flush (RadixCacheCpp.reset): the registered versions' slots and
    the queued builds' documents are gone with the tree."""
    _versions.clear()
    _version_builds.clear()
    _version_build_keys.clear()
    _version_build_final.clear()


def next_version_build(idle):
    """Scheduler side: the next background build piece to start, as (rid,
    token ids), or None. One piece at a time, and only when the scheduler
    reports idle, so a build never shares a forward step with a real request;
    an unfinished job resumes at the next idle moment."""
    if not (SGLANG_DAG_VERSIONS and _version_builds and idle) or _version_builds_inflight:
        return None
    job = _version_builds[0]
    doc_len = len(job["ids"]) - job["doc_off"]
    end = min(doc_len, job["done"] + _VERSION_BUILD_CHUNK)
    rid = f"{VERSION_BUILD_RID_PREFIX}{job['key']}-{end}"
    if end >= doc_len:
        _version_builds.popleft()
        _version_build_final[rid] = (job["doc_off"], doc_len)
    else:
        job["done"] = end
    _version_builds_inflight.add(rid)
    return rid, job["ids"][:job["doc_off"] + end]


def record_versions(req, kv_indices, tree):
    """Register the documents this request computed itself after
    _pick_version found no close enough version. kv_indices: the request's
    slots by position, read before cache_finished_req frees or hands them to
    the tree (the tree adopts them as they are, so the slot ids stay valid)."""
    _version_builds_inflight.discard(req.rid)
    pending = getattr(req, "version_pending", None)
    req.version_pending = None
    final = _version_build_final.pop(req.rid, None)
    if final is not None:  # last piece of a build: its whole document is the version
        pending = [final]
    for q_off, length in pending or []:
        if q_off >= kv_indices.numel():
            continue
        key = _version_key(req.fill_ids[q_off:q_off + length])
        slots = _versions.setdefault(key, [])
        slots.append(int(kv_indices[q_off]))
        del slots[:-SGLANG_DAG_VERSIONS_MAX]  # oldest drop out; LRU evicts their KV
        _dump_jsonl(req.rid, 0, q_off, length, None, None, None, "VersionStore",
                    path="version_store",
                    extra={"n_versions": len(slots), "tree_tokens": int(tree.total_size())})


def record_tree_size(req, tree):
    _dump_jsonl(req.rid, 0, 0, 0, None, None, None, "TreeSize", path="tree_size",
                extra={"tree_tokens": int(tree.total_size()),
                       "evictable_tokens": int(tree.evictable_size()),
                       "protected_tokens": int(tree.protected_size())})


def _score_and_partition(*args, **kwargs):
    from sglang.srt.mem_cache.splice_timing import timed
    with timed("splice.score_partition"):
        return _score_and_partition_impl(*args, **kwargs)


def _score_and_partition_impl(req, tree, kvcache, node_id, q_off, length, page_size,
                              node_off=0, recipient_prefix_tokens=None, recipient_slots=None,
                              interior=False):
    """Divergence-score a REUSE run and return a full ordered KEEP/RECOMPUTE
    island partition tiling [q_off, q_off+length) with no gaps/overlaps,
    instead of _score_and_trim's single front/back trim count. Used by the
    scatter-recompute path (SGLANG_SPLICE_SCATTER_ENABLE) so a selector's
    real (possibly non-contiguous) picks can apply as interior islands, not
    just a collapsed trailing run.

    Mirrors _score_and_trim's divergence scoring exactly (same real
    tree.ancestor_tokens(node_id) lookup, same d_repr computation via the
    recipient's own preceding KV vs. the donor's context-free opening KV),
    but instead of
    collapsing the selector's chosen local positions to two edge counts,
    tiles the whole chunk in page_size-sized LOCAL blocks (local position 0
    == q_off), marks each block RECOMPUTE if the selector chose any position
    inside it, and merges adjacent same-kind blocks into one island. The
    trailing block may be shorter than page_size if length isn't a page
    multiple.

    recipient_prefix_tokens/recipient_slots let a caller override the
    default (req.fill_ids[:q_off] / req.prefix_indices) with a fresher
    reference -- Phase A's match_prefix needs this since req.prefix_indices
    is intentionally stale/frozen for an already-dag-touched request across
    chunked-prefill rounds (see radix_cache_cpp.py's call site and
    _score_and_trim_dag_merge's own recipient_slots parameter). Default None
    preserves this function's own Phase-B-original behavior exactly.

    Returns a single [("KEEP", q_off, length)] island when scatter is
    disabled or the divergence-guided recompute budget is zero -- exact
    short-circuit parity with _score_and_trim's (0, 0).
    """
    whole_keep = [("KEEP", q_off, length)]
    if not (SGLANG_SPLICE_SCATTER_ENABLE or interior) or length <= 0:
        return whole_keep

    # SGLANG_SPLICE_QPOS: when the question position fixes this splice's
    # budget at 0% or 100%, the divergence score cannot change it -- skip the
    # scoring (Jaccard, d_repr KV reads, block weights) entirely
    qp = qpos_register(req, tree)
    # Exact-context reuse (SGLANG_SPLICE_EXACT_CONTEXT=1): the donor computed
    # this span under exactly the reader's preceding tokens at the same
    # positions, so its KV is what a fresh prefill gives -- keep it whatever
    # the repair rule says (e.g. a request's own earlier history that the
    # DAG's path linking returns as a splice instead of a prefix match).
    if SGLANG_SPLICE_EXACT_CONTEXT and _exact_context(req, tree, node_id, node_off, q_off):
        _dump_jsonl(req.rid, node_id, q_off, length, None, 0.0, 0, "ExactContext",
                    n_islands=1, n_recompute_applied=0, n_keep_applied=length,
                    path="interior" if interior else "scatter", extra=qp)
        return whole_keep
    # Edit-point repair (SGLANG_SPLICE_EDIT_REPAIR=K with the provenance
    # policy; INFIXCACHE_AGENTIC_PLAN.md section 6): a same-task span is kept
    # except its first K tokens, which sit right after the edit (the request's
    # history changed just before the span, e.g. an elided tool output) and
    # are recomputed with the new context.
    if (SGLANG_SPLICE_EDIT_REPAIR > 0 and divergence_mod.REPAIR_POLICY == "provenance"
            and divergence_mod.provenance_keep(req.rid, node_id)):
        k = min(length, -(-SGLANG_SPLICE_EDIT_REPAIR // page_size) * page_size)
        _dump_jsonl(req.rid, node_id, q_off, length, None, k / length, k, "EditRepair",
                    n_islands=2 if k < length else 1, n_recompute_applied=k,
                    n_keep_applied=length - k, path="interior" if interior else "scatter",
                    extra={**(qp or {}), "prov_task": divergence_mod.task_tag(req.rid),
                           "donor_tag": divergence_mod.task_tag(req.rid)})
        return [("RECOMPUTE", q_off, k)] + ([("KEEP", q_off + k, length - k)] if k < length else [])
    if qp is not None:
        fr = divergence_mod.fixed_ratio(req.rid, q_off, node_id)
        if fr in (0.0, 1.0):
            n = length if fr == 1.0 else 0
            extra = qp
            if divergence_mod.REPAIR_POLICY == "provenance":
                extra = {**qp, "prov_task": divergence_mod.task_tag(req.rid),
                         "donor_tag": (int(divergence_mod._NODE_TAG_FN(int(node_id)))
                                       if divergence_mod._NODE_TAG_FN else None)}
            if n and SGLANG_SPLICE_REPAIR_LAYERS is not None:
                ok = _record_layer_repair(req, tree, node_id, node_off, q_off, length)
                extra = {**extra, "repair_layers": SGLANG_SPLICE_REPAIR_LAYERS if ok else None}
            _dump_jsonl(req.rid, node_id, q_off, length, None, fr, n, "QposFixed",
                        n_islands=1, n_recompute_applied=n, n_keep_applied=length - n,
                        path="interior" if interior else "scatter", extra=extra)
            return [("RECOMPUTE", q_off, length)] if n else whole_keep

    donor_prefix_tokens = []
    if recipient_prefix_tokens is None:
        recipient_prefix_tokens = req.fill_ids[:q_off]
    try:
        donor_prefix_tokens = tree.ancestor_tokens(
            node_id, divergence_mod.MAX_COMPARE_TOKENS)
    except (RuntimeError, IndexError):
        pass

    donor_suffix_keys = None
    recipient_suffix_keys = None
    donor_chunk_keys = None
    donor_evicted = False
    ref_slots = req.prefix_indices if recipient_slots is None else recipient_slots
    try:
        num_layers = getattr(kvcache, "layer_num", None) or kvcache.num_layers
        probe_layer = divergence_mod.resolve_probe_layer(num_layers)
        probe_n = min(divergence_mod.MAX_REPR_TOKENS, length, len(ref_slots))
        if probe_n > 0:
            k_buf = kvcache.get_key_buffer(probe_layer)
            recipient_suffix_keys = k_buf[ref_slots[-probe_n:].long()]
            donor_slots = tree.node_device_indices(node_id)[:probe_n].long()
            donor_suffix_keys = k_buf[donor_slots]
            chunk_slots = tree.node_device_indices(node_id)[
                node_off:node_off + length].long()
            if chunk_slots.numel() == length:
                donor_chunk_keys = k_buf[chunk_slots]
    except (RuntimeError, IndexError):
        donor_evicted = True

    score = divergence_mod.score_splice(
        donor_prefix_tokens, recipient_prefix_tokens,
        donor_suffix_keys=donor_suffix_keys,
        recipient_suffix_keys=recipient_suffix_keys,
        donor_evicted=donor_evicted,
        n_chunk=length,
    )
    study = None
    if SGLANG_SPLICE_VERSION_STUDY:
        d_ctx = _context_distance(tree, kvcache, node_id, ref_slots)
        study = {"d_ctx": None if d_ctx is None else round(d_ctx, 5)}
    hp = getattr(req, "head_probe", None)
    if hp is not None and hp.get("h") is not None and hp.get("rest_q_off") == q_off:
        # SGLANG_SPLICE_HEAD_PROBE: the budget comes from the measured head
        # deviation instead of d_struct/d_repr (kept in the dump)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr,
                                               head_probe_d(hp["h"]), score.lca_len,
                                               score.d_repr_skipped_evicted)
        study = {**(study or {}), "head_h": round(hp["h"], 5), "head_tokens": hp["head"],
                 "doc_len": hp["len"]}
    elif gap_probe_h(req) is not None:
        # SGLANG_SPLICE_GAP_PROBE: one measured h sets every run's budget
        gh = gap_probe_h(req)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, head_probe_d(gh),
                                               score.lca_len, score.d_repr_skipped_evicted)
        study = {**(study or {}), "head_h": round(gh, 5),
                 "probe": ("median: " + req.gap_probe.get("why", "")) if req.gap_probe.get("none")
                 else "gap"}
    elif SGLANG_SPLICE_CTX_JACCARD:  # same override as _score_and_trim
        jac = ctx_jaccard(donor_prefix_tokens, recipient_prefix_tokens)
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jaccard_d(jac),
                                               score.lca_len, score.d_repr_skipped_evicted)
        study = {**(study or {}), "ctx_jaccard": round(jac, 5)}
    if SGLANG_SPLICE_JUNCTION or SGLANG_SPLICE_JUNCTION_SCORE:
        jd = junction_distance(tree, kvcache, node_id, ref_slots)
        if jd is not None:
            study = {**(study or {}), "junction_d": round(jd[0], 5),
                     "junction_pool_d": round(jd[1], 5)}
            if SGLANG_SPLICE_JUNCTION_SCORE and hp is None:
                score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, jd[0],
                                                       score.lca_len, score.d_repr_skipped_evicted)
    qp = qpos_register(req, tree)
    if qp is not None:
        study = {**(study or {}), **qp}
    if interior and SGLANG_SPLICE_XVER:
        return _xver_partition(req, tree, node_id, node_off, q_off, length, page_size, score,
                               study=study)
    r, n_recompute = divergence_mod.recompute_budget(score.d, length, rid=req.rid, q_off=q_off, node_id=node_id)
    if n_recompute <= 0:
        if study is not None:  # the version study's no-repair run still needs the scores
            _dump_jsonl(req.rid, node_id, q_off, length, score, r, 0, "None",
                        n_islands=1, n_recompute_applied=0, n_keep_applied=length,
                        path="interior" if interior else "scatter", extra=study)
        return whole_keep

    unit = max(page_size, SGLANG_SPLICE_REPAIR_BLOCK // page_size * page_size)
    att = _attention_units(req, q_off, length, unit) if interior else None
    selector_name, floor = "QAttn", False
    if att is None and interior and SGLANG_SPLICE_QUESTION_BLOCKS:
        att, floor = _question_units(req, q_off, length, unit)
        selector_name = "QOverlap"
    if att is not None:
        # SGLANG_SPLICE_BLOCK_WEIGHTS / SGLANG_SPLICE_QUESTION_BLOCKS: the
        # blocks the question attends to / mentions most
        if SGLANG_SPLICE_EXACT_BUDGET:
            recompute_page, page_size = _exact_units(att, unit, length, n_recompute,
                                                     page_size, floor)
            blocks = sorted({i * page_size // unit for i, c in enumerate(recompute_page) if c})
        else:
            if floor:
                att = [float("inf")] * min(SGLANG_SPLICE_FRONT_FLOOR_BLOCKS, len(att)) \
                    + att[SGLANG_SPLICE_FRONT_FLOOR_BLOCKS:]
            recompute_page, page_size = _ranked_units(att, unit, length, n_recompute)
            blocks = [u for u, c in enumerate(recompute_page) if c]
        study = {**(study or {}), "blocks": blocks, "n_blocks": -(-length // unit)}
    else:
        meta = divergence_mod.SpliceChunkMeta(n_chunk=length, donor_id=node_id,
                                               recipient_id=req.rid,
                                               donor_chunk_keys=donor_chunk_keys)
        selector = divergence_mod.resolve_selector()
        selector_name = type(selector).__name__
        idx = selector.select(meta, n_recompute).tolist()
        if not idx:
            return whole_keep
        if interior:
            # tile by repair blocks instead of pages (see _interior_recompute_units)
            recompute_page, page_size = _interior_recompute_units(idx, length, page_size,
                                                                  n_recompute)
        else:
            recompute_page = [False] * -(-length // page_size)
            for i in idx:
                if 0 <= i < length:
                    recompute_page[i // page_size] = True

    partition = _tile_partition(recompute_page, page_size, length, q_off)
    if interior:
        partition = _cap_keep_islands(partition, SGLANG_SPLICE_MAX_KEEP_ISLANDS)

    n_recompute_applied = sum(ln for k, _, ln in partition if k == "RECOMPUTE")
    n_keep_applied = sum(ln for k, _, ln in partition if k == "KEEP")
    _dump_jsonl(req.rid, node_id, q_off, length, score, r, n_recompute,
                selector_name, n_islands=len(partition),
                n_recompute_applied=n_recompute_applied, n_keep_applied=n_keep_applied,
                path="interior" if interior else "scatter", extra=study)
    return partition


def _xver_partition(req, tree, node_id, node_off, q_off, length, page_size, score,
                    study=None):
    """SGLANG_SPLICE_XVER's half of _score_and_partition: calibrate a chunk
    with no profile yet (recompute all of it, profile it at finish), else
    score and pick blocks from its profile. score is the d_struct/d_repr
    score, kept in the dump for comparison; its d is replaced. Under
    SGLANG_SPLICE_VERSION_STUDY every splice calibrates (study: extra dump
    fields)."""
    whole_keep = [("KEEP", q_off, length)]
    if divergence_mod.R_MAX <= 0:
        return whole_keep  # r_max=0 kill switch: no repair, no calibration either
    unit = max(page_size, SGLANG_SPLICE_REPAIR_BLOCK // page_size * page_size)
    try:
        key = _xver_key(tree.node_tokens(node_id)[node_off:node_off + length])
    except RuntimeError:
        return whole_keep
    profile = None if SGLANG_SPLICE_VERSION_STUDY else _xver_profiles.get(key)
    if SGLANG_SPLICE_VERSION_STUDY:
        devs = _study_blocks.get(str(req.rid).split("-", 1)[-1])
        if devs is not None and len(devs) == -(-length // unit):
            profile = [devs, unit, 0.0]  # d=0: r = RMIN, the sweep's fixed budget
    if profile is None:
        pending = getattr(req, "xver_pending", None) or []
        if all(p[0] != key for p in pending):  # match_prefix re-runs every round
            pending.append((key, node_id, node_off, q_off, length, unit))
        req.xver_pending = pending
        partition = [("RECOMPUTE", q_off, length)]
        _dump_jsonl(req.rid, node_id, q_off, length, score, 1.0, length, "XVerCalibration",
                    n_islands=1, n_recompute_applied=length, n_keep_applied=0,
                    path="interior", extra=study)
        return partition

    # SGLANG_SPLICE_CTX_JACCARD: the Jaccard d sets the budget and the profile
    # only ranks the units; otherwise the profile's mean deviation is d
    if not SGLANG_SPLICE_CTX_JACCARD:
        d = max(0.0, min(1.0, profile[2]))
        score = divergence_mod.DivergenceScore(score.d_struct, score.d_repr, d, score.lca_len,
                                               score.d_repr_skipped_evicted)
    r, n_recompute = divergence_mod.recompute_budget(score.d, length, rid=req.rid, q_off=q_off, node_id=node_id)
    if n_recompute <= 0:
        return whole_keep
    devs, unit, _ = profile
    att = _attention_units(req, q_off, length, unit)
    if att is not None:  # SGLANG_SPLICE_BLOCK_WEIGHTS: deviation the question would see
        devs = [a * w for a, w in zip(att, devs)]
    recompute_page, unit = _ranked_units(devs, unit, length, n_recompute)
    partition = _cap_keep_islands(_tile_partition(recompute_page, unit, length, q_off),
                                  SGLANG_SPLICE_MAX_KEEP_ISLANDS)
    n_recompute_applied = sum(ln for k, _, ln in partition if k == "RECOMPUTE")
    _dump_jsonl(req.rid, node_id, q_off, length, score, r, n_recompute,
                "XVerProfile+QAttn" if att is not None else "XVerProfile",
                n_islands=len(partition), n_recompute_applied=n_recompute_applied,
                n_keep_applied=length - n_recompute_applied, path="interior", extra=study)
    return partition


def _tile_partition(recompute_page, page_size, length, q_off):
    """Merge per-block RECOMPUTE flags into ordered (kind, q_off, length)
    islands tiling [q_off, q_off+length)."""
    partition = []
    cur_kind, cur_start, cur_len = None, 0, 0
    for p in range(len(recompute_page)):
        p_start = p * page_size
        p_len = min(page_size, length - p_start)
        kind = "RECOMPUTE" if recompute_page[p] else "KEEP"
        if kind == cur_kind:
            cur_len += p_len
        else:
            if cur_kind is not None:
                partition.append((cur_kind, q_off + cur_start, cur_len))
            cur_kind, cur_start, cur_len = kind, p_start, p_len
    if cur_kind is not None:
        partition.append((cur_kind, q_off + cur_start, cur_len))
    return partition


def _materialize_reuse_span(req, tree, pool, kvcache, node_id, node_off, length,
                             q_off, insert_offset, borrow=False):
    """Allocate own slots and copy+rope-shift donor KV for one REUSE run.

    Shared by the leading-edge fold loop (splice_fold_contiguous) and the
    mid-round gap-fold path (find_gap_span). Caller has already done
    stale-donor verification and length clipping/page-alignment. Returns
    own_slots (LongTensor) or None if allocation failed. Also locks the
    donor node for the request's lifetime (released in cache_finished_req).
    """
    # ── HEADROOM GUARD: don't pin a donor when the pool is tight ──
    # locking converts `length` tokens evictable -> protected; if that
    # would eat into headroom other in-flight requests are counting on as
    # reclaimable, skip the splice (fall back to recompute) instead of
    # admitting demand evict()/collect_leaves() can't back. Mirrors the
    # guard in apply_splice - this path (materialize-time, used by
    # splice_fold_contiguous/find_gap_spans/_splice_fold_scatter) locks
    # donors just as permanently and needs the same protection, otherwise
    # concurrent requests can pin the pool into a livelock: nobody has
    # room to extend, so nobody finishes, so nothing ever unlocks.
    free_size = pool.available_size()
    evictable_size = tree.evictable_size()
    HEADROOM_FACTOR = float(os.environ.get("SGLANG_SPLICE_HEADROOM", "1.5"))
    if free_size + evictable_size - length < length * HEADROOM_FACTOR:
        return None

    donor_slots = tree.node_device_indices(node_id)[
        node_off:node_off + length].long()
    xb = None  # donor's NTK bucket when it differs from the request's
    if _bucket_mismatch(req, donor_slots):
        # bucketed dynamic NTK: donor computed in another bucket. Reusable only
        # under SGLANG_ROPE_CROSS_BUCKET_MAX_GAP, and only copied + re-rotated
        # (K must be in the reader's frequencies, so never shared in place).
        from sglang.srt.layers.rotary_embedding.rope_spec import cross_bucket_donor
        xb = None if SGLANG_DAG_INPLACE_SHARE else cross_bucket_donor(req, donor_slots)
        if xb is None:
            return None
        borrow = False
    n_copy = length
    if borrow:
        # SGLANG_SPLICE_GAP_INPLACE: K carries no RoPE, so the donor's slots
        # are valid at this position as they are; share them, don't copy --
        # except a head the request already holds earlier in its row (e.g. a
        # passage's first token, stored in the prefix every prompt shares).
        # Borrowed again, one slot would sit at two positions; the finish
        # insert cannot link that (the slot's node is an ancestor of the
        # request's own path), leaves the rest of the request out of the
        # tree, and its next turn re-splices other requests' copies
        # (adaptive_repair.md section 32). Copy that head instead.
        with _timed("gaps.held_head"):
            n_copy = _held_head(req, donor_slots)
        if n_copy and (getattr(pool, "page_size", 1) or 1) > 1:
            n_copy = length  # a partial own page would misalign; copy it all
        if n_copy == 0:
            tree.lock_ref(node_id, True)
            req.splice_locked_nodes = getattr(req, "splice_locked_nodes", [])
            req.splice_locked_nodes.append(node_id)
            return donor_slots
    own = pool.alloc(n_copy)
    if own is None:
        return None
    own = own.to(donor_slots.device, dtype=torch.long)
    src = donor_slots[:n_copy]

    delta = q_off - (insert_offset + node_off)
    delta_t = (torch.full((n_copy,), delta, dtype=torch.long,
                          device=donor_slots.device)
               if delta != 0 and not SGLANG_DAG_INPLACE_SHARE else None)

    num_layers = (getattr(kvcache, "layer_num", None)
                  or kvcache.num_layers)
    if xb is not None:
        # cross-bucket: rotate even at delta 0 (the frequencies differ)
        # GPU-synchronized under SGLANG_SPLICE_TIMING=1 (the extra copy-path time
        # of cross-bucket reuse); a no-op otherwise
        from sglang.srt.mem_cache.splice_timing import timed_sync as _timed_sync
        _copy_t = _timed_sync("gaps.copy_layers_cross_bucket"); _copy_t.__enter__()
        ar = torch.arange(n_copy, device=donor_slots.device)
        s1, s2 = _cross_bucket_specs(req, xb)
        keys = across_keys(kvcache, src, insert_offset + node_off + ar, s1,
                           q_off + ar, s2, num_layers)
        from sglang.srt.layers.rotary_embedding.rope_spec import note_cross_bucket
        note_cross_bucket(req, xb, n_copy, q_off)
    else:
        _copy_t = _timed("gaps.copy_layers"); _copy_t.__enter__()
        p_old = (insert_offset + node_off
                 + torch.arange(n_copy, device=donor_slots.device)) if delta_t is not None else None
        keys = shifted_keys(kvcache, src, delta_t, num_layers, p_old, spec=_req_spec(req))
    for layer_id, k in keys:
        kvcache.get_key_buffer(layer_id)[own] = k
        v_buf = kvcache.get_value_buffer(layer_id)
        v_buf[own] = v_buf[src]
    _tag_own(req, own)

    _copy_t.__exit__(None, None, None)
    tree.lock_ref(node_id, True)
    req.splice_locked_nodes = getattr(req, "splice_locked_nodes", [])
    req.splice_locked_nodes.append(node_id)
    return torch.cat([own, donor_slots[n_copy:]]) if n_copy < length else own


def _held_head(req, donor_slots):
    """How many leading donor_slots the request already holds in its row
    (req.prefix_indices)."""
    held = getattr(req, "prefix_indices", None)
    if held is None or len(held) == 0 or donor_slots.numel() == 0:
        return 0
    dup = torch.isin(donor_slots, torch.as_tensor(held, device=donor_slots.device).long())
    if not bool(dup[0]):
        return 0
    return int(dup.numel()) if bool(dup.all()) else int(torch.argmin(dup.int()))


def find_gap_spans(req, tree_cache, plan, cursor, end, max_gaps=1):
    """Find and materialize up to `max_gaps` qualifying REUSE runs strictly
    between cursor and end (i.e. NOT at the leading edge - splice_fold_contiguous
    already consumed anything reachable there).

    `plan` is the same tree.walk_plan(...) result already computed for
    fold/splice_segs this round - not recomputed here. `plan`'s entries are a
    monotonically-increasing, non-overlapping partition of the sequence by
    q_off (relied on elsewhere, e.g. splice_fold_contiguous's `q_off >=
    cursor: break`), so a single linear pass collecting every qualifying
    entry is sufficient - no need to track a moving "already claimed" cursor
    beyond the original `cursor`/`end` bounds, since candidates can't overlap.

    Both each span's start and end (absolute offsets in req.fill_ids, i.e.
    from this request's own token position 0 - NOT relative to cursor) must
    be page-size multiples: the caller (mem_cache/common.py's
    alloc_for_extend) over-allocates a full contiguous window and frees each
    gap's sub-range back to the paged allocator, which frees at page
    granularity (`free_index // page_size`), and physical pages for a
    request's own sequence are always assigned at absolute multiples of
    page_size from its position 0 (see alloc_extend_kernel's num_part1/
    num_pages_before, anchored on pre_len/seq_len, not on any particular
    round's cursor). A non-page-aligned boundary would free (and thus
    corrupt) part of a page still in use by the kept tokens either side.

    Returns a list of (offset, length, own_slots) tuples, in increasing
    offset order; empty if nothing qualifies.
    """
    tree = tree_cache.tree
    pool = tree_cache.token_to_kv_pool_allocator
    kvcache = pool._kvcache
    page_size = getattr(tree_cache, "page_size", 1) or 1

    spans = []
    for kind, q_off, length, node_id, node_off in plan:
        if len(spans) >= max_gaps:
            break
        if kind != 1 or q_off <= cursor or q_off >= end:
            continue
        if q_off % page_size != 0:
            continue
        length = min(length, end - q_off)
        length = length // page_size * page_size
        if length <= 0:
            continue
        if SGLANG_DAG_VERSIONS:
            if q_off < getattr(req, "version_recompute_until", 0):
                continue  # this request computes the document itself (_pick_version)
            picked = _pick_version(req, tree, kvcache, node_id, node_off, q_off, length,
                                   page_size)
            if picked is None:
                continue
            node_id, node_off, length = picked

        with _timed("gaps.verify_tokens"):
            toks = tree.node_tokens(node_id)
            same = toks[node_off:node_off + length] == req.fill_ids[q_off:q_off + length]
        if not same:
            continue

        if SGLANG_SPLICE_INTERIOR_REPAIR:
            # Same adaptive placement as the fold and DAG-merge paths (blocks
            # at the front, middle, tail or a mix, e.g. the question-chosen
            # blocks): each KEEP island becomes its own gap and the RECOMPUTE
            # islands between them are computed normally. With
            # SGLANG_SPLICE_NO_REUSE_CAP every mid-prompt reuse run lands
            # here, and _score_and_trim below could only trim front/back.
            with _timed("gaps.score_partition"):
                partition = _score_and_partition(req, tree, kvcache, node_id, q_off, length,
                                                 page_size, node_off=node_off, interior=True)
            insert_off = tree.node_insert_offset(node_id)
            for kind, off, ln in partition:
                if kind != "KEEP" or ln <= 0 or len(spans) >= max_gaps:
                    continue
                with _timed("gaps.materialize"):
                  own = _materialize_reuse_span(req, tree, pool, kvcache, node_id,
                                               node_off + (off - q_off), ln, off, insert_off,
                                               borrow=SGLANG_SPLICE_GAP_INPLACE)
                if own is not None:
                    spans.append((off, int(ln), own))
            continue

        n_front, n_back = _score_and_trim(req, tree, kvcache, node_id, q_off, length,
                                           page_size, front_trimmable=True, node_off=node_off)
        if n_front or n_back:
            if n_front + n_back >= length:
                continue  # nothing left worth reusing; leave as ordinary COMPUTE
            node_off += n_front
            q_off += n_front
            length -= (n_front + n_back)

        insert_off = tree.node_insert_offset(node_id)
        own = _materialize_reuse_span(req, tree, pool, kvcache, node_id,
                                       node_off, length, q_off, insert_off,
                                       borrow=SGLANG_SPLICE_GAP_INPLACE)
        if own is None:
            continue

        #print(f"[SPLICE-GAP] rid={req.rid[:8]} q_off={q_off} len={length}",
        #      flush=True)
        spans.append((q_off, int(length), own))

    return spans


def materialize_front_repair_gaps(req, tree_cache, cursor, end, limit):
    """Consume req.front_repair_gaps -- an increasing list of (q_off, length,
    node_id, node_off) reuse runs, left by Phase A's match_prefix or
    splice_fold_contiguous (one run for SGLANG_SPLICE_FRONT_REPAIR, one per
    later KEEP island for SGLANG_SPLICE_INTERIOR_REPAIR) -- and materialize
    each as a find_gap_spans-format (offset, length, own_slots) gap. Already
    scored/dumped by its producer, so no rescoring here. A run that no longer
    fits strictly inside (cursor, min(end, limit)), overlaps the previous one,
    or fails verification/allocation is skipped: its tokens are just
    computed. `limit` is where the caller's existing gaps begin.
    """
    pending = getattr(req, "front_repair_gaps", None) or []
    req.front_repair_gaps = None
    tree = tree_cache.tree
    pool = tree_cache.token_to_kv_pool_allocator
    page_size = getattr(tree_cache, "page_size", 1) or 1
    end = min(end, limit)
    spans = []
    for q_off, length, node_id, node_off in pending:
        lo = spans[-1][0] + spans[-1][1] if spans else cursor
        if q_off <= lo or q_off >= end or q_off % page_size != 0:
            continue
        length = min(length, end - q_off) // page_size * page_size
        if length <= 0:
            continue
        try:
            toks = tree.node_tokens(node_id)
        except RuntimeError:
            continue  # donor evicted/split since it was scored
        if toks[node_off:node_off + length] != req.fill_ids[q_off:q_off + length]:
            continue
        own = _materialize_reuse_span(req, tree, pool, pool._kvcache, node_id, node_off,
                                      length, q_off, tree.node_insert_offset(node_id),
                                      borrow=SGLANG_SPLICE_GAP_INPLACE)
        if own is not None:
            spans.append((q_off, int(length), own))
    return spans


def splice_fold_contiguous(req, tree_cache, min_reuse, plan):
    """Skip compute for REUSE spans contiguous with the prefix.

    For each leading plan segment that (a) is REUSE, (b) starts exactly at
    len(prefix_indices), and (c) passes apply-time token verification:
    allocate own slots, copy donor KV rotated to target positions, append
    slots to req.prefix_indices. Returns total tokens skipped.

    `plan` is a pre-computed tree.walk_plan(req.fill_ids, min_reuse) result -
    walk_plan rescans the whole sequence (anchor hashing is O(len(fill_ids)))
    so callers that also need the plan for other purposes (e.g. splice_segs)
    should compute it once and share it, not call walk_plan twice per round.
    """
    tree = tree_cache.tree
    pool = tree_cache.token_to_kv_pool_allocator
    kvcache = pool._kvcache  # same object scheduler passes to apply_splice
 
    total = 0
    cursor = len(req.prefix_indices)
    if getattr(req, "phase_a_chain_planned", False):
        # SGLANG_SPLICE_REPAIR_CHAIN: Phase A already planned the repair and
        # gaps of every chained segment; folding here would re-reuse the
        # tokens it chose to recompute, or replace its gaps with one
        return 0
    # never absorb the last token: extend must compute >= 1 token
    max_take = len(req.fill_ids) - 1 - cursor
    
    #print(f"[SPLICE-TRY] rid={req.rid[:8]} plen={len(req.prefix_indices)} n={len(plan)}", flush=True)
    for kind, q_off, length, node_id, node_off in plan:
        if kind != 1 or q_off != cursor:
            # walk consecutive plan entries only while they extend the prefix
            if q_off >= cursor:
                break
            continue
        length = min(length, max_take - total)
        # pool.alloc() is page-granular (paged KV cache) and silently rounds
        # down to a page multiple if length isn't page-aligned, leaving the
        # donor K/V slice longer than what actually got allocated - align
        # length to the page boundary ourselves before using it anywhere.
        page_size = getattr(tree_cache, "page_size", 1) or 1
        length = length // page_size * page_size
        if length <= 0:
            break
        if SGLANG_DAG_VERSIONS:
            if q_off < getattr(req, "version_recompute_until", 0):
                break  # this request computes the document itself (_pick_version)
            picked = _pick_version(req, tree, kvcache, node_id, node_off, q_off, length,
                                   page_size)
            if picked is None:
                break
            node_id, node_off, length = picked

        # apply-time verification (stale-donor guard)
        toks = tree.node_tokens(node_id)
        if toks[node_off:node_off + length] != req.fill_ids[q_off:q_off + length]:
            break

        # front_trimmable=False: this path only ever extends prefix_indices
        # by a contiguous append starting exactly at cursor, so only the
        # BACK of the run can be trimmed (fold less, stop earlier) without
        # the gap-fold's scatter machinery. SGLANG_SPLICE_FRONT_REPAIR hands
        # a front-trimmed run to that machinery instead of folding it here.
        if SGLANG_SPLICE_INTERIOR_REPAIR:
            # fold the leading KEEP run; later KEEP runs become gap spans
            # around the recomputed blocks, consumed this same round
            partition = _score_and_partition(req, tree, kvcache, node_id, q_off, length,
                                             page_size, node_off=node_off, interior=True)
            lead, gaps = partition_to_gaps(partition, node_id, node_off, q_off)
            if gaps:
                req.front_repair_gaps = gaps
            if lead == 0:
                break  # span starts with a recomputed block; nothing to fold
            length = lead
            n_front = n_back = 0
        else:
            n_front, n_back = _score_and_trim(req, tree, kvcache, node_id, q_off, length,
                                               page_size, front_trimmable=SGLANG_SPLICE_FRONT_REPAIR,
                                               node_off=node_off)
        if n_front:
            if n_front + n_back < length:
                req.front_repair_gaps = [(q_off + n_front, length - n_front - n_back,
                                          node_id, node_off + n_front)]
            break  # front band is ordinary compute this round; nothing to fold
        if n_back:
            if n_back >= length:
                break  # nothing left worth folding this round
            length -= n_back

        insert_off = tree.node_insert_offset(node_id)
        own = _materialize_reuse_span(req, tree, pool, kvcache, node_id,
                                       node_off, length, q_off, insert_off)
        if own is None:
            break
        own = own.to(req.prefix_indices.device, dtype=req.prefix_indices.dtype)

        req.prefix_indices = torch.cat([req.prefix_indices, own])
        # not yet consumed by a prefill; see schedule_batch.init_next_round_input
        req.pending_fold_slots = getattr(req, "pending_fold_slots", []) + [own]
        total += int(length)
        cursor += int(length)
        if getattr(req, "front_repair_gaps", None):
            break  # the rest of this span is recomputed blocks + pending gaps

    return total


def _splice_fold_scatter(req, tree_cache, plan):
    """Scatter-recompute analog of splice_fold_contiguous: fold each leading
    KEEP island of a SGLANG_SPLICE_SCATTER_ENABLE partition (see
    _score_and_partition), stopping at the first RECOMPUTE island -- that
    span is left for ordinary compute, never folded here -- and persisting
    the remaining islands across scheduling rounds via
    req.scatter_plan/scatter_plan_idx/scatter_plan_node_id/
    scatter_plan_node_off_base.

    Two entry paths:
      - No plan in flight (req.scatter_plan is None): find the leading
        walk_plan REUSE entry at the current cursor (same matching rule as
        splice_fold_contiguous) and score a fresh partition for it via
        _score_and_partition.
      - Plan in flight: if the stored island at scatter_plan_idx still
        starts exactly at the current cursor, resume from it directly (same
        donor node, same partition, no rescoring). If the cursor has
        drifted from the prediction (e.g. a round only partially consumed a
        RECOMPUTE island), the stored plan is stale: drop it and fall
        through to re-scanning the caller's (fresh, re-walked every round)
        `plan` at the new cursor, rather than folding at a wrong offset.

    Returns total tokens folded (zero-compute skipped) this call.
    """
    tree = tree_cache.tree
    pool = tree_cache.token_to_kv_pool_allocator
    kvcache = pool._kvcache
    page_size = getattr(tree_cache, "page_size", 1) or 1
    cursor = len(req.prefix_indices)
    max_take = len(req.fill_ids) - 1 - cursor  # never absorb the last token

    partition = req.scatter_plan
    idx = req.scatter_plan_idx
    node_id = req.scatter_plan_node_id
    node_off_base = req.scatter_plan_node_off_base

    if partition is not None and idx < len(partition) and partition[idx][1] != cursor:
        partition = None  # stale prediction; drop and rescore fresh below

    if partition is None:
        node_id = None
        for kind, q_off, length, p_node_id, node_off in plan:
            if kind == 1 and q_off == cursor:
                node_id, node_off_base = p_node_id, node_off - q_off
                partition = _score_and_partition(
                    req, tree, kvcache, p_node_id, q_off, length, page_size,
                    node_off=node_off,
                )
                req.scatter_plan_q_off = q_off
                break
        if node_id is None:
            return 0
        idx = 0

    insert_off = tree.node_insert_offset(node_id)
    total = 0
    while idx < len(partition):
        kind, off, length = partition[idx]
        if off != cursor:
            break  # safety net; the staleness check above should already catch this
        if kind == "RECOMPUTE":
            idx += 1
            break  # falls through to ordinary compute; nothing to fold here
        length_full = length
        length = min(length_full, max_take - total)
        if length <= 0:
            break
        node_off = node_off_base + off
        own = _materialize_reuse_span(req, tree, pool, kvcache, node_id,
                                       node_off, length, off, insert_off)
        if own is None:
            break
        own = own.to(req.prefix_indices.device, dtype=req.prefix_indices.dtype)
        req.prefix_indices = torch.cat([req.prefix_indices, own])
        total += int(length)
        cursor += int(length)
        if length < length_full:
            # max_take clipped this island short -- resume mid-island next call
            partition = list(partition)
            partition[idx] = (kind, off + length, length_full - length)
            break
        idx += 1

    if idx >= len(partition):
        req.scatter_plan = None
        req.scatter_plan_idx = 0
        req.scatter_plan_q_off = None
        req.scatter_plan_node_id = None
        req.scatter_plan_node_off_base = None
    else:
        req.scatter_plan = partition
        req.scatter_plan_idx = idx
        req.scatter_plan_node_id = node_id
        req.scatter_plan_node_off_base = node_off_base

    """print(f"[SCATTER-TRY] rid={req.rid[:8]} cursor={len(req.prefix_indices)} "
          f"folded={total}", flush=True)"""
    return total


def apply_splice(batch, tree, token_to_kv_pool, rope_rotate_fn=None, diff_mode=True):
    """Copy donor KV into each request's own slots for REUSE segments.

    delta = q_off - (node.insert_offset + node_off): donor K was RoPE'd at its
    ABSOLUTE position from sequence start (insert_offset + intra-node offset);
    q_off is the absolute target position. V is RoPE-invariant, never rotated.
    diff_mode: keep compute on; stash copies and let check_splice_diff compare.
    """
    for req in batch.reqs:
        from sglang.srt.mem_cache.bucket_namespace import set_request_bucket
        set_request_bucket(getattr(tree, 'tree', tree), req)
        for kind, q_off, length, node_id, node_off in getattr(req, "splice_segs", []):
            computed_end = len(req.prefix_indices) + req.extend_input_len
            if q_off + length > computed_end:
                #print(f"[SPLICE-DEFER] rid={req.rid[:8]} q={q_off}")
                continue
            # node_id was planned earlier (at req init); by apply time the
            # donor node may have been evicted/split out from under it
            # (split_node/evict invalidate handles) - treat a missing node
            # the same as a stale/mismatched donor: skip, don't crash.
            try:
                donor_toks = tree.node_tokens(node_id)
            except RuntimeError:
                #print(f"[SPLICE-SKIP] rid={req.rid[:8]} donor node gone")
                continue
            if donor_toks[node_off:node_off + length] != req.fill_ids[q_off:q_off + length]:
                #print(f"[SPLICE-SKIP] rid={req.rid[:8]} stale donor")
                continue

            donor_idx_full = tree.node_device_indices(node_id)
            donor_slots = donor_idx_full[node_off:node_off + length].long()
            if _bucket_mismatch(req, donor_slots):
                continue  # bucketed dynamic NTK: donor computed in another bucket
            own_slots = batch.req_to_token_pool.req_to_token[
                req.req_pool_idx, q_off:q_off + length].long()
            """print(f"[SPLICE-DEBUG] rid={req.rid[:8]} node={node_id} node_off={node_off} "
                  f"len={length} toks_len={len(donor_toks)} idx_len={len(donor_idx_full)} "
                  f"donor_slots0={donor_slots[:3].tolist()} own_slots0={own_slots[:3].tolist()} "
                  f"donor_tok0={donor_toks[node_off:node_off+3]} "
                  f"query_tok0={req.fill_ids[q_off:q_off+3]}")"""

            insert_off = tree.node_insert_offset(node_id)
            delta = q_off - (insert_off + node_off)

            num_layers = (getattr(token_to_kv_pool, "layer_num", None)
                          or token_to_kv_pool.num_layers)
            delta_t = None
            if delta != 0 and not SGLANG_DAG_INPLACE_SHARE:
                delta_t = torch.full((length,), delta, dtype=torch.long,
                                     device=own_slots.device)
            #print(f"[SPLICE-DELTA] rid={req.rid[:8]} q={q_off} ins={insert_off} noff={node_off} d={delta} n={length}")

            # ── HEADROOM GUARD: don't pin a donor when the pool is tight ──
            # locking converts `length` tokens evictable -> protected; if that
            # would eat into headroom other in-flight requests are counting
            # on as reclaimable, skip the splice (fall back to recompute)
            # instead of admitting demand evict()/collect_leaves() can't back.
            free_size = batch.token_to_kv_pool_allocator.available_size()
            evictable_size = tree.evictable_size()
            HEADROOM_FACTOR = float(os.environ.get("SGLANG_SPLICE_HEADROOM", "1.5"))
            if free_size + evictable_size - length < length * HEADROOM_FACTOR:
                """print(f"[SPLICE-SKIP] rid={req.rid[:8]} low headroom "
                      f"free={free_size} evictable={evictable_size} pin={length}")"""
                continue

            # lock donor for request lifetime (released in cache_finished_req)
            tree.lock_ref(node_id, True)
            req.splice_locked_nodes = getattr(req, "splice_locked_nodes", [])
            req.splice_locked_nodes.append(node_id)

            for layer_id, k in shifted_keys(
                    token_to_kv_pool, donor_slots,
                    None if delta_t is None else delta_t.to(donor_slots.device), num_layers,
                    insert_off + node_off + torch.arange(length, device=donor_slots.device),
                    spec=_req_spec(req)):
                k_buf = token_to_kv_pool.get_key_buffer(layer_id)
                v_buf = token_to_kv_pool.get_value_buffer(layer_id)

                if diff_mode:
                    req.splice_pending = getattr(req, "splice_pending", [])
                    req.splice_pending.append(
                        (layer_id, own_slots.clone(), k, v_buf[donor_slots].clone()))
                else:
                    k_buf[own_slots] = k
                    v_buf[own_slots] = v_buf[donor_slots]

    """print(f"[SPLICE-APPLY] reqs={len(batch.reqs)} "
          f"segs={sum(len(getattr(r, 'splice_segs', [])) for r in batch.reqs)}")"""
 
 
def check_splice_diff(batch, token_to_kv_pool):
    """diff_mode verification: after forward, compare copied vs computed KV."""
    for req in batch.reqs:
        for layer_id, slots, k_copy, v_copy in getattr(req, "splice_pending", []):
            k_buf = token_to_kv_pool.get_key_buffer(layer_id)
            v_buf = token_to_kv_pool.get_value_buffer(layer_id)
            dk = (k_buf[slots].float() - k_copy.float()).abs().max().item()
            dv = (v_buf[slots].float() - v_copy.float()).abs().max().item()
            if layer_id in (0, 1):
                print(f"[SPLICE-DIFF] rid={req.rid[:8]} L{layer_id} "
                      f"max|dK|={dk:.4f} max|dV|={dv:.4f}")
                if dv > 0.01:
                    print(f"[SPLICE-RAW] rid={req.rid[:8]} L{layer_id} slot0={slots[0].item()} "
                          f"v_copy0={v_copy[0,0,:4].float().tolist()} "
                          f"v_computed0={v_buf[slots][0,0,:4].float().tolist()}")
        req.splice_pending = []
 
# ── (c) tree side ── one new binding needed:
#   .def("node_device_indices", [](RadixTree& t, NodeHandle id) {
#        return t.impl()->id2node(id)->_unsafe_device_indices(); })
#
# ── expectations in diff_mode ──
#  dV ≈ 0 exactly (V is position-independent → copy is exact)
#  dK small but NONZERO (donor context differs → K differs beyond RoPE;
#  this is the HKVD-known approximation). If dV is LARGE → offset/slot bug.
#  That single signal separates "wiring bug" from "expected approximation".
 