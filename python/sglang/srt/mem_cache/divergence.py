"""
divergence.py -- M1: per-splice divergence scoring for DAG KV-cache splicing.

Computes a cheap divergence score d in [0, 1] between a donor's and a
recipient's ancestor prefixes, maps it to a recomputation budget r, and
selects which chunk-local token positions to recompute. See
DIVERGENCE_GUIDED_RECOMPUTE.md for the full design.

M1 scope: scoring math + selection only, no wiring into apply_splice /
splice_fold_contiguous / find_gap_spans. Callers pass already-materialized
prefix token ids and probe-layer Key tensors; this module does not touch the
tree or the KV pool itself.

TODO(ancestor-walk-binding): the spec's "cheap LCA via DAG/radix walk from
root" fast path assumes a parent-walk / ancestor-token binding on the C++
tree. No such binding exists today (RadixTreeCpp only exposes match_prefix,
walk_plan, node_tokens, node_device_indices, node_insert_offset, ...; no
parent() or ancestor-token accessor is bound to Python). compute_d_struct
below always uses the direct-token-compare fallback described in the spec,
capped at MAX_COMPARE_TOKENS. Revisit at M2 wiring time: either add a new
C++ binding, or accept the capped-compare approximation as the permanent
implementation.

TODO(pre-rope-storage): donor KVs carry donor-context RoPE; not addressed
here (see dag_splice.py). Recomputed tokens get correct positions
automatically via the normal forward pass.
"""

import collections
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

# ── env-tunable defaults (ad hoc os.environ.get, matching dag_splice.py) ────
MAX_COMPARE_TOKENS = int(os.environ.get("SGLANG_SPLICE_MAX_COMPARE_TOKENS", "8192"))
# Caps the divergent-suffix sample fed into the d_repr mean-pool. Not in the
# spec's math (mean-pool is defined over the whole suffix) -- added because
# the GPU reduction cost scales with suffix length and blows the < 0.1ms
# budget above ~4K tokens (measured: 8192 uncapped ~0.12-0.14ms vs ~0.08ms
# capped, flat across sizes). Takes the tail (tokens closest to the fold
# boundary, i.e. most relevant to the recompute decision) -- a bounded
# sample is a reasonable estimate of the mean for this purpose.
MAX_REPR_TOKENS = int(os.environ.get("SGLANG_SPLICE_MAX_REPR_TOKENS", "2048"))
R_MIN = float(os.environ.get("SGLANG_SPLICE_RMIN", "0.0"))
R_MAX = float(os.environ.get("SGLANG_SPLICE_RMAX", "0.30"))
GAMMA = float(os.environ.get("SGLANG_SPLICE_GAMMA", "1.0"))
# Per-request budget bounds: rid -> (r_min, r_max), registered when the
# request is created from its sampling_params.custom_params
# {"splice_rmin": .., "splice_rmax": ..} (register_request_budget); either
# missing falls back to SGLANG_SPLICE_RMIN / RMAX.
_REQ_BUDGET = {}
# Per-splice bounds by question position: rid -> (question_end, bounds for a
# chunk at or after question_end, bounds for a chunk before it). Set by
# dag_splice.qpos_register; a chunk's q_off picks the side.
_REQ_SPLIT = {}
# custom_params {"question_end": token offset right after the question}, sent
# by a client that knows its prompt layout (dag_splice.qpos_register).
_REQ_QEND = {}
# custom_params {"exact_insert": 1}: a background re-prefill of a finished
# turn (adaptive_repair.md section 32d) -- its finished insert stores the
# freshly computed KV as the request's own copy instead of linking cached
# copies (radix_cache_cpp.cache_finished_req, plain insert).
_REQ_EXACT = set()

# Provenance-aware repair (SGLANG_SPLICE_REPAIR_POLICY=provenance;
# benchmark/agentic/INFIXCACHE_AGENTIC_PLAN.md section 4.1). A request sends
# custom_params {"task_id": <string>}; every tree node it inserts is tagged
# with that task (RadixCacheCpp._set_insert_tag -> TreeNode.tag, inherited on
# split). A reused span whose donor node was CREATED by the reader's own task
# (its KV was computed under the same task context) is kept unrepaired; any
# other span falls through to the existing rule (question position, explicit
# budget, divergence). Default "qpos" changes nothing.
REPAIR_POLICY = os.environ.get("SGLANG_SPLICE_REPAIR_POLICY", "qpos")
assert REPAIR_POLICY in ("qpos", "provenance"), REPAIR_POLICY
_TASK_TAGS = {}   # task_id string -> task tag (>= 1)
_REQ_TASK = {}    # rid -> task tag
_NODE_TAG_FN = None  # set by RadixCacheCpp: node_id -> creator id (TreeNode.tag)
# decisions made, for the dump / analysis
PROV_STATS = {"same_task": 0, "other_task": 0}

# Exact-context reuse (SGLANG_SPLICE_EXACT_CONTEXT=1, dag_splice).
EXACT_CONTEXT = os.environ.get("SGLANG_SPLICE_EXACT_CONTEXT", "0") == "1"
# Node creators, for both rules: with either on, every insert tags its new
# nodes with a per-request creator id (TreeNode.tag, inherited on split) and
# this map keeps creator id -> (task tag, the token ids the creator inserted).
# A node's KV at offset j was computed by its creator at absolute position
# node_insert_offset + j under creator_tokens[:that position] -- the creator's
# own context, which the node's m_parent chain is NOT once paths link through
# borrowed nodes (SGLANG_DAG_HANG_BORROWED). Bounded LRU; an evicted creator
# just reads as unknown (no exact keep, no provenance keep).
TRACK_CREATORS = REPAIR_POLICY == "provenance" or EXACT_CONTEXT
_CREATORS = collections.OrderedDict()
_CREATORS_CAP = int(os.environ.get("SGLANG_SPLICE_CREATORS_CAP", "8192"))
_NEXT_CREATOR = [0]


def task_tag(rid):
    return _REQ_TASK.get(rid)


def creator_register(req, token_ids):
    """Creator id for this request's inserts (stable across its chunked and
    finished inserts); records its task and the tokens it inserted."""
    cid = getattr(req, "_creator_id", None)
    if cid is None:
        _NEXT_CREATOR[0] += 1
        cid = req._creator_id = _NEXT_CREATOR[0]
    task = getattr(req, "_prov_task", None)
    if task is None:
        task = _REQ_TASK.get(req.rid)
    _CREATORS[cid] = (task, list(token_ids))
    _CREATORS.move_to_end(cid)
    while len(_CREATORS) > _CREATORS_CAP:
        _CREATORS.popitem(last=False)
    return cid


def _creator(node_id):
    if _NODE_TAG_FN is None or node_id is None:
        return None
    try:
        return _CREATORS.get(int(_NODE_TAG_FN(int(node_id))))
    except Exception:
        return None


def provenance_keep(rid, node_id):
    """True when the provenance policy keeps this span unrepaired: the donor
    node was created by a request of the reader's own task."""
    if REPAIR_POLICY != "provenance":
        return False
    t = _REQ_TASK.get(rid)
    c = _creator(node_id)
    if t is None or c is None:
        return False
    same = c[0] == t
    PROV_STATS["same_task" if same else "other_task"] += 1
    return same


def exact_context(fill_ids, node_id, node_off, q_off, insert_offset):
    """True when the donor node's creator computed this span at the reader's
    position q_off under exactly the reader's preceding tokens."""
    c = _creator(node_id)
    if c is None or insert_offset + node_off != q_off:
        return False
    toks = c[1]
    return len(toks) >= q_off and toks[:q_off] == fill_ids[:q_off]


def register_request_budget(rid, custom_params):
    if not isinstance(custom_params, dict):
        return
    if custom_params.get("task_id") is not None:
        _REQ_TASK[rid] = _TASK_TAGS.setdefault(str(custom_params["task_id"]), len(_TASK_TAGS) + 1)
    lo, hi = custom_params.get("splice_rmin"), custom_params.get("splice_rmax")
    if lo is not None or hi is not None:
        _REQ_BUDGET[rid] = (None if lo is None else float(lo), None if hi is None else float(hi))
    if custom_params.get("question_end") is not None:
        _REQ_QEND[rid] = int(custom_params["question_end"])
    if custom_params.get("exact_insert"):
        _REQ_EXACT.add(rid)


def exact_insert(rid):
    return rid in _REQ_EXACT


def release_request_budget(rid):
    _REQ_BUDGET.pop(rid, None)
    _REQ_SPLIT.pop(rid, None)
    _REQ_QEND.pop(rid, None)
    _REQ_EXACT.discard(rid)
    _REQ_TASK.pop(rid, None)


W_STRUCT = float(os.environ.get("SGLANG_SPLICE_WSTRUCT", "0.5"))
# Where d_struct is measured. "boundary" (default, original behavior): at the
# chunk's first token only. "chunk": averaged over every chunk position -- see
# compute_d_struct. The budget r(d) is a fraction of the WHOLE chunk, and a
# chunk token at local index j also attends to chunk[:j], which donor and
# recipient share, so the boundary value overstates the divergence of all
# but the first few tokens.
DSTRUCT_MODE = os.environ.get("SGLANG_SPLICE_DSTRUCT_MODE", "boundary")
# Probe layer override; default resolved per-model via resolve_probe_layer().
_PROBE_LAYER_OVERRIDE = os.environ.get("SGLANG_SPLICE_PROBE_LAYER")
# Which SpliceTokenSelector _score_and_trim/_score_and_trim_dag_merge use;
# "boundary" (default) preserves existing arm c/d behavior unchanged.
SELECTOR_NAME = os.environ.get("SGLANG_SPLICE_SELECTOR", "boundary")


def _tp_world_size() -> int:
    """TP world size, or 1 when the distributed groups aren't initialized
    (unit tests, single-GPU engines, ingestion-only paths)."""
    try:
        from sglang.srt.distributed import get_tensor_model_parallel_world_size

        return get_tensor_model_parallel_world_size()
    except Exception:
        return 1


def _tp_all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    from sglang.srt.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(t)


def resolve_selector() -> "SpliceTokenSelector":
    if SELECTOR_NAME == "frequency":
        return FrequencySelector()
    return BoundaryBandSelector()


def resolve_probe_layer(num_layers: int) -> int:
    """Default probe layer is num_layers // 2; overridable for ablations."""
    if _PROBE_LAYER_OVERRIDE is not None:
        return int(_PROBE_LAYER_OVERRIDE)
    return num_layers // 2


# ── chunk metadata / selector interface (spec 4.3) ──────────────────────────


@dataclass(frozen=True)
class SpliceChunkMeta:
    """Describes one spliced chunk for token selection.

    n_chunk: number of tokens in the spliced chunk.
    front_boundary: chunk-local index of the "front edge" -- where the
        recipient's differing context meets the chunk (0 for a leading-edge
        fold; may differ for a gap-fold's interior chunk). Kept for future
        selectors; BoundaryBandSelector currently treats index 0 as front and
        n_chunk-1 as back symmetric to this field.
    donor_id / recipient_id: opaque identifiers, carried through for logging
        only (JSONL dump in M3); not used by scoring/selection math.
    donor_chunk_keys: the SPLICED CHUNK's own donor K-vectors (probe layer),
        shape [n_chunk, H_kv, head_dim] -- NOT the same tensor as d_repr's
        donor_suffix_keys (which is always the donor document's opening
        tokens, a context-free reference signal, regardless of where in the
        document this particular chunk sits). Optional: only FrequencySelector
        uses it; None for callers that don't fetch it (e.g. tests exercising
        BoundaryBandSelector only).
    """

    n_chunk: int
    front_boundary: int = 0
    donor_id: Optional[object] = None
    recipient_id: Optional[object] = None
    donor_chunk_keys: Optional[torch.Tensor] = None


class SpliceTokenSelector(ABC):
    @abstractmethod
    def select(self, chunk_meta: SpliceChunkMeta, n_recompute: int) -> torch.Tensor:
        """Return sorted int32 indices (chunk-local) of tokens to recompute."""


class BoundaryBandSelector(SpliceTokenSelector):
    """Exponential decay from both chunk edges, front weighted 2:1 over back.

    Deterministic given (n_chunk, n_recompute): score(i) = FRONT_WEIGHT *
    exp(-i/tau) + BACK_WEIGHT * exp(-(n_chunk-1-i)/tau), tau scales with
    n_chunk so the band width is proportional across chunk sizes. Ties broken
    by ascending index for reproducibility.
    """

    FRONT_WEIGHT = 2.0
    BACK_WEIGHT = 1.0

    def select(self, chunk_meta: SpliceChunkMeta, n_recompute: int) -> torch.Tensor:
        n_chunk = chunk_meta.n_chunk
        if n_recompute <= 0 or n_chunk <= 0:
            return torch.zeros(0, dtype=torch.int32)
        n_recompute = min(n_recompute, n_chunk)
        # Vectorized, bit-exact with the previous pure-Python
        # list-comprehension + sorted(key=lambda) version (verified equal over
        # n_chunk 1..4096 x r 0.01..1.0). That version cost 0.33ms at
        # n_chunk=1024 and 1.27ms at 4096 -- 7-14x over this module's own
        # "< 0.1ms/splice" budget -- because it built an n_chunk-element list
        # of math.exp calls and then sorted it with a tuple-building lambda
        # key. np.argsort(kind="stable") reproduces the (-score, index)
        # tie-break exactly: stable order preserves ascending index among
        # equal scores.
        tau = max(1.0, n_chunk / 32.0)
        i = np.arange(n_chunk, dtype=np.float64)
        scores = self.FRONT_WEIGHT * np.exp(-i / tau) + self.BACK_WEIGHT * np.exp(
            -(n_chunk - 1 - i) / tau
        )
        order = np.argsort(-scores, kind="stable")
        chosen = np.sort(order[:n_recompute])
        return torch.from_numpy(chosen.astype(np.int32))


def compute_frequency_importance(
    chunk_keys: torch.Tensor, high_pass_frac: float = 0.5
) -> torch.Tensor:
    """Per-position "criticality" score via frequency-domain high-pass filtering.

    Approximation of CacheTune's offline frequency-domain profiling -- that
    paper's exact methodology (built offline, over a corpus) isn't public, so
    this is a real but simplified per-chunk stand-in: treat the K-vector
    sequence as a multi-channel signal over token position, remove the
    low-frequency (slowly-varying, mutually-redundant) component via an FFT
    high-pass filter, and score each position by the residual's magnitude
    (mean-pooled over heads/channels). Positions with a large high-frequency
    residual are where the chunk's content changes abruptly -- the token-level
    detail a purely-positional selector (BoundaryBandSelector) has no way to
    see.

    chunk_keys: [n_chunk, H_kv, head_dim]. Returns: [n_chunk] float tensor.
    """
    n_chunk = chunk_keys.shape[0]
    if n_chunk < 4:
        return torch.ones(n_chunk)
    flat = chunk_keys.reshape(n_chunk, -1).float()  # [n_chunk, H_kv*head_dim]
    spectrum = torch.fft.rfft(flat, dim=0)  # [n_freq, C]
    n_freq = spectrum.shape[0]
    cutoff = max(1, int(n_freq * (1 - high_pass_frac)))
    spectrum = spectrum.clone()
    spectrum[:cutoff] = 0  # zero the low frequencies, keep the high-freq residual
    residual = torch.fft.irfft(spectrum, n=n_chunk, dim=0)  # [n_chunk, C]
    return residual.abs().mean(dim=1)


class FrequencySelector(SpliceTokenSelector):
    """CacheTune-style selector: pick chunk positions by content-based
    "criticality" (frequency-domain residual energy, see
    compute_frequency_importance) instead of BoundaryBandSelector's purely
    positional front/back-edge decay.

    Approximation, not a faithful port -- CacheTune's actual offline
    frequency-domain profiling methodology isn't public (see
    compute_frequency_importance docstring).

    KNOWN LIMITATION shared with any non-edge-anchored selector under the
    current trim-application code (dag_splice.py::_score_and_trim,
    radix_cache_cpp.py::_score_and_trim_dag_merge): both callers only ever
    apply the TRAILING CONTIGUOUS run extracted from whatever select()
    returns (front_trimmable=False at both call sites). If this selector's
    top-scoring positions aren't clustered at the chunk's tail, the actually
    applied trim can be smaller than n_recompute, sometimes zero -- the same
    class of silent budget-vs-applied mismatch already found and logged for
    BoundaryBandSelector (see PROJECT_STATUS_NEW.md's "M4 round 4"). Falls
    back to a plain trailing run of size n_recompute when donor_chunk_keys
    isn't provided, so it always returns a usable (if content-blind) result.
    """

    def select(self, chunk_meta: SpliceChunkMeta, n_recompute: int) -> torch.Tensor:
        n_chunk = chunk_meta.n_chunk
        if n_recompute <= 0 or n_chunk <= 0:
            return torch.zeros(0, dtype=torch.int32)
        n_recompute = min(n_recompute, n_chunk)
        keys = chunk_meta.donor_chunk_keys
        if keys is None or keys.shape[0] != n_chunk:
            chosen = list(range(n_chunk - n_recompute, n_chunk))
            return torch.tensor(chosen, dtype=torch.int32)
        # one device->host copy, then a stable sort (ties go to the earlier
        # position) -- a per-position .item() here was one GPU sync per token
        # and cost ~13 ms per call on a 1K-token segment
        importance = compute_frequency_importance(keys).float().cpu()
        order = torch.sort(-importance, stable=True).indices[:n_recompute]
        return torch.sort(order).values.to(torch.int32)


class DeviationSelector(SpliceTokenSelector):
    """CacheBlend-style selector; needs a full-attention deviation pass. Not in M1."""

    def select(self, chunk_meta: SpliceChunkMeta, n_recompute: int) -> torch.Tensor:
        raise NotImplementedError(
            "DeviationSelector requires a deviation pass over full attention "
            "(CacheBlend-style); not implemented in M1."
        )


# ── divergence score (spec 4.1) ──────────────────────────────────────────────


def compute_d_struct(
    donor_prefix_tokens: Sequence[int],
    recipient_prefix_tokens: Sequence[int],
    max_compare_tokens: int = MAX_COMPARE_TOKENS,
    n_chunk: int = 0,
    mode: Optional[str] = None,
) -> Tuple[float, int]:
    """Structural divergence via longest-common-prefix of two token-id prefixes.

    lca_len is computed by direct compare over at most max_compare_tokens
    tokens of each side (see TODO(ancestor-walk-binding) at module top for
    why the tree-walk fast path isn't used). len(P_D)/len(P_R) in the
    denominator use the *true* (uncapped) prefix lengths, so if either
    prefix is longer than max_compare_tokens and they are in fact identical
    beyond the cap, d_struct will be a conservative overestimate -- a known
    approximation of the capped fallback, not a bug.

    Performance note: pass numpy/torch arrays, not plain Python lists, if
    the caller already has one -- np.asarray is zero-copy on an existing
    array but must box/unbox every element when converting a fresh Python
    list, which alone costs ~0.1-0.7ms at the 8K-token cap (measured),
    blowing the whole scoring budget on list conversion. Callers should
    keep/cache token ids as arrays rather than rebuild a list per splice.

    mode="chunk" (SGLANG_SPLICE_DSTRUCT_MODE) with n_chunk > 0 averages the
    same ratio over the chunk: chunk token j attends to its prefix plus
    chunk[:j], which both sides share, so
        d_j = (len_d + len_r - 2*lca_len) / (len_d + len_r + 2*j)
    and d_struct = mean over j in [0, n_chunk). d_0 is the boundary value, so
    this only ever lowers d_struct, and does so more for long chunks.

    Returns (d_struct, lca_len), d_struct in [0, 1].
    """
    len_d, len_r = len(donor_prefix_tokens), len(recipient_prefix_tokens)
    denom = len_d + len_r
    if denom == 0:
        return 0.0, 0

    # Vectorized LCP (numpy, not a per-element Python loop) -- this is the
    # "~free" token-level comparison the spec calls for; a plain Python
    # zip/break loop measured ~0.1-0.5ms at chunk size 2K-8K, blowing the
    # < 0.1ms/splice budget on its own.
    n_cmp = min(len_d, len_r, max_compare_tokens)
    if n_cmp == 0:
        lca_len = 0
    else:
        d_arr = np.asarray(donor_prefix_tokens[:n_cmp])
        r_arr = np.asarray(recipient_prefix_tokens[:n_cmp])
        mismatches = np.nonzero(d_arr != r_arr)[0]
        lca_len = int(mismatches[0]) if mismatches.size else n_cmp

    mode = DSTRUCT_MODE if mode is None else mode
    if mode == "chunk" and n_chunk > 0:
        j = np.arange(n_chunk, dtype=np.float64)
        d_struct = float(np.mean((denom - 2.0 * lca_len) / (denom + 2.0 * j)))
    else:
        d_struct = 1.0 - (2.0 * lca_len) / denom
    return max(0.0, min(1.0, d_struct)), lca_len


def compute_d_repr(
    donor_suffix_keys: Optional[torch.Tensor],
    recipient_suffix_keys: Optional[torch.Tensor],
    donor_evicted: bool = False,
    max_repr_tokens: int = MAX_REPR_TOKENS,
) -> Tuple[float, bool]:
    """Representational divergence between the two prefixes' divergent suffixes.

    donor_suffix_keys / recipient_suffix_keys: [suffix_len, H_kv, head_dim]
    Key tensors, already resolved to the probe layer and already sliced to
    the divergent suffix (tokens strictly after lca_len). Do NOT pass Key/
    Value tensors of the spliced chunk itself -- the chunk's tokens are
    identical by construction; this must measure the prefixes' divergence.

    Heads are pooled by mean-over-sequence then concatenated (not averaged)
    before the cosine similarity, to retain per-head signal.

    donor_evicted: set True if the donor's probe-layer pages were
    offloaded/evicted mid-flight -- forces d_repr=0 and is reported back via
    the second return value so the caller can bump a
    d_repr_skipped_evicted counter. This is distinct from a legitimately
    empty divergent suffix (also d_repr=0, but skipped=False).

    Performance note: the two mean-pools run as GPU reductions (required --
    suffixes can be thousands of tokens), but the resulting vectors are tiny
    (H_kv * head_dim elements), so the cosine similarity itself is finished
    on CPU via a single combined device->host transfer. Doing the whole
    chain (cast/mean/reshape/cosine/clamp) eagerly on GPU costs ~0.15-0.2ms
    in kernel-launch overhead alone regardless of chunk size (measured) --
    over the < 0.1ms/splice budget; batching the transfer gets this to
    ~0.09ms. Two separate .cpu() calls (one per side) cost more than one
    combined transfer, so the two pooled vectors are stacked before the
    single sync.

    Returns (d_repr, skipped_evicted), d_repr in [0, 1].
    """
    if donor_evicted:
        return 0.0, True
    if donor_suffix_keys is None or recipient_suffix_keys is None:
        return 0.0, False
    if donor_suffix_keys.shape[0] == 0 or recipient_suffix_keys.shape[0] == 0:
        return 0.0, False

    if donor_suffix_keys.shape[0] > max_repr_tokens:
        donor_suffix_keys = donor_suffix_keys[-max_repr_tokens:]
    if recipient_suffix_keys.shape[0] > max_repr_tokens:
        recipient_suffix_keys = recipient_suffix_keys[-max_repr_tokens:]

    k_bar_d = donor_suffix_keys.mean(dim=0).reshape(-1)
    k_bar_r = recipient_suffix_keys.mean(dim=0).reshape(-1)

    # ── tensor-parallel correctness ──────────────────────────────────────
    # Under TP>1 each rank holds a DIFFERENT slice of the KV heads, so the
    # pooled vectors above are per-rank partials. Computing the cosine from
    # them locally makes every rank derive a different d_repr -> different
    # recompute budget -> different trim -> different prefix lengths, and the
    # ranks then deadlock on the next collective (observed: arm D hangs under
    # tp_size=2 while arm E, which never scores a splice, runs fine).
    #
    # cos = dot(a,b) / (||a|| * ||b||), and each of dot, ||a||^2, ||b||^2 is a
    # plain SUM over the head dimension that TP has partitioned -- so summing
    # the three partials across ranks reconstructs the exact single-GPU value,
    # not an approximation. Three scalars per splice.
    if _tp_world_size() > 1:
        stats = torch.stack([
            torch.dot(k_bar_d.float(), k_bar_r.float()),
            k_bar_d.float().pow(2).sum(),
            k_bar_r.float().pow(2).sum(),
        ])
        stats = _tp_all_reduce_sum(stats)
        dot_ab, norm_a_sq, norm_b_sq = stats.cpu().numpy()
        denom = float(np.sqrt(norm_a_sq) * np.sqrt(norm_b_sq))
        cos = float(dot_ab / denom) if denom > 1e-8 else 0.0
        d_repr = max(0.0, min(1.0, (1.0 - cos) / 2.0))
        return d_repr, False

    pooled = torch.stack([k_bar_d, k_bar_r]).float().cpu().numpy()
    a, b = pooled[0], pooled[1]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0
    d_repr = max(0.0, min(1.0, (1.0 - cos) / 2.0))
    return d_repr, False


def combined_divergence(
    d_struct: float, d_repr: float, w_struct: Optional[float] = None
) -> float:
    """d = w_struct * d_struct + (1 - w_struct) * d_repr, clamped to [0, 1]."""
    w = W_STRUCT if w_struct is None else w_struct
    d = w * d_struct + (1.0 - w) * d_repr
    return max(0.0, min(1.0, d))


@dataclass(frozen=True)
class DivergenceScore:
    d_struct: float
    d_repr: float
    d: float
    lca_len: int
    d_repr_skipped_evicted: bool


def score_splice(
    donor_prefix_tokens: Sequence[int],
    recipient_prefix_tokens: Sequence[int],
    donor_suffix_keys: Optional[torch.Tensor] = None,
    recipient_suffix_keys: Optional[torch.Tensor] = None,
    donor_evicted: bool = False,
    w_struct: Optional[float] = None,
    max_compare_tokens: int = MAX_COMPARE_TOKENS,
    n_chunk: int = 0,
) -> DivergenceScore:
    """Orchestrates compute_d_struct + compute_d_repr + combined_divergence.
    n_chunk: spliced chunk length, used only by DSTRUCT_MODE="chunk"."""
    d_struct, lca_len = compute_d_struct(
        donor_prefix_tokens, recipient_prefix_tokens, max_compare_tokens,
        n_chunk=n_chunk,
    )
    d_repr, skipped = compute_d_repr(
        donor_suffix_keys, recipient_suffix_keys, donor_evicted
    )
    d = combined_divergence(d_struct, d_repr, w_struct)
    return DivergenceScore(d_struct, d_repr, d, lca_len, skipped)


# ── budget mapping (spec 4.2) ────────────────────────────────────────────────


def budget_from_divergence(
    d: float,
    r_min: Optional[float] = None,
    r_max: Optional[float] = None,
    gamma: Optional[float] = None,
) -> float:
    """r(d) = clamp(r_min + (r_max - r_min) * d^gamma, r_min, r_max)."""
    r_min = R_MIN if r_min is None else r_min
    r_max = R_MAX if r_max is None else r_max
    gamma = GAMMA if gamma is None else gamma
    r = r_min + (r_max - r_min) * (d**gamma)
    return max(r_min, min(r_max, r))


def num_recompute_tokens(r: float, n_chunk: int) -> int:
    """n_recompute = ceil(r * n_chunk). r_max=0 => always 0 (kill switch)."""
    return math.ceil(r * n_chunk)


def request_bounds(rid, q_off=None, node_id=None):
    """(r_min, r_max) registered for this request (and, with per-splice
    bounds, this chunk's side of the question); None = the global default.
    node_id: the donor node, for the provenance policy (same-task donor ->
    (0, 0), kept unrepaired)."""
    if provenance_keep(rid, node_id):
        return 0.0, 0.0
    lo, hi = _REQ_BUDGET.get(rid, (None, None)) if rid is not None else (None, None)
    if rid in _REQ_SPLIT and q_off is not None and rid not in _REQ_BUDGET:
        q_end, after_q, before_q = _REQ_SPLIT[rid]
        lo, hi = after_q if q_off >= q_end else before_q
    return lo, hi


def fixed_ratio(rid, q_off=None, node_id=None):
    """The recompute ratio when this request's bounds fix it whatever the
    divergence score (r_min == r_max after clamping), else None."""
    lo, hi = request_bounds(rid, q_off, node_id)
    r0, r1 = budget_from_divergence(0.0, lo, hi), budget_from_divergence(1.0, lo, hi)
    return r0 if r0 == r1 else None


def recompute_budget(
    d: float,
    n_chunk: int,
    r_min: Optional[float] = None,
    r_max: Optional[float] = None,
    gamma: Optional[float] = None,
    rid=None,
    q_off=None,
    node_id=None,
) -> Tuple[float, int]:
    """rid: use that request's registered bounds (register_request_budget)
    where r_min / r_max aren't given; with per-splice bounds (_REQ_SPLIT),
    the chunk's q_off picks them; node_id: the donor (provenance policy)."""
    lo, hi = request_bounds(rid, q_off, node_id)
    r_min = lo if r_min is None else r_min
    r_max = hi if r_max is None else r_max
    r = budget_from_divergence(d, r_min, r_max, gamma)
    return r, num_recompute_tokens(r, n_chunk)
