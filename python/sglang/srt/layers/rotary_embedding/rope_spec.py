"""One place that turns a model config into the RoPE rotation InfixCache uses.

InfixCache reuses a cached key span at a position other than the one it was
computed at. That is exact only when the rotation at position p is a pure
function of p: R(p + d) = R(d) R(p) for every d. All RoPE variants below
whose per-dimension frequencies do not depend on the prompt length satisfy
this (default, linear, llama3, yarn, partial rotary). Dynamic NTK and
longrope pick frequencies from the total sequence length, so a span cached
under one prompt length has a different rotation under another one; those
are refused (`splice_supported`).

Two consumers:
  * copy path (SGLANG_DAG_INPLACE_SHARE=0): cached K is post-RoPE; a span
    moved by d positions is rotated by R(d) (`rotate_by_delta`).
  * in-kernel path (SGLANG_DAG_INPLACE_SHARE=1): cached K is pre-RoPE and
    FlashInfer's fused attention rotates q/k by in-request position. That
    kernel only computes freq_i = theta^(-2i/d) / rope_scale over the full
    head dim, so it can express default and linear RoPE only
    (`fused_rope_scale`).

`inv_freq` is computed in float32 with the same operations as HF transformers
(and SGLang's get_rope): at position 32k one float32 ulp of the angle is
~4e-3 rad, so the frequencies must be bit-identical, not merely close.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# RoPE types whose frequencies depend on the current sequence length.
LENGTH_DEPENDENT_TYPES = ("dynamic", "longrope")
SUPPORTED_TYPES = ("default", "linear", "llama3", "yarn")


@dataclass(frozen=True)
class RopeSpec:
    rope_type: str
    theta: float
    head_dim: int
    rotary_dim: int
    is_neox: bool
    inv_freq: Tuple[float, ...]  # one per rotated pair, len rotary_dim // 2
    attention_factor: float  # multiplies cos and sin (YaRN mscale), else 1
    params: Tuple[Tuple[str, Any], ...] = ()

    @property
    def length_dependent(self) -> bool:
        return self.rope_type in LENGTH_DEPENDENT_TYPES

    @property
    def fused_rope_scale(self) -> Optional[float]:
        """rope_scale for FlashInfer's fused ROPE_LLAMA, or None if that
        kernel cannot express this rotation."""
        if self.rotary_dim != self.head_dim or not self.is_neox:
            return None
        if self.attention_factor != 1.0:
            return None
        if self.rope_type == "default":
            return 1.0
        if self.rope_type == "linear":
            return float(dict(self.params)["factor"])
        return None

    def inv_freq_tensor(self, device=None) -> torch.Tensor:
        return _inv_freq_cached(self, str(torch.device(device or "cpu")))

    def describe(self) -> str:
        extra = ", ".join(f"{k}={v}" for k, v in self.params)
        return (f"rope_type={self.rope_type} theta={self.theta} head_dim={self.head_dim} "
                f"rotary_dim={self.rotary_dim} neox={self.is_neox} "
                f"attention_factor={self.attention_factor:.6g}" + (f" ({extra})" if extra else ""))


@functools.lru_cache(maxsize=16)
def _inv_freq_cached(spec: "RopeSpec", device: str) -> torch.Tensor:
    return torch.tensor(spec.inv_freq, dtype=torch.float32, device=device)


def _rope_params(hf_config) -> dict:
    """Merged rope parameters across transformers 4.x (rope_theta +
    rope_scaling) and 5.x (rope_parameters)."""
    p = {}
    rp = getattr(hf_config, "rope_parameters", None)
    if isinstance(rp, dict):
        p.update(rp)
    rs = getattr(hf_config, "rope_scaling", None)
    if isinstance(rs, dict):
        for k, v in rs.items():
            p.setdefault(k, v)
    if "rope_theta" not in p and getattr(hf_config, "rope_theta", None) is not None:
        p["rope_theta"] = hf_config.rope_theta
    if "partial_rotary_factor" not in p and getattr(hf_config, "partial_rotary_factor", None):
        p["partial_rotary_factor"] = hf_config.partial_rotary_factor
    if "original_max_position_embeddings" not in p and getattr(
            hf_config, "original_max_position_embeddings", None):
        p["original_max_position_embeddings"] = hf_config.original_max_position_embeddings
    rtype = p.get("rope_type", p.get("type")) or "default"
    if rtype == "su":  # old Phi-3 name
        rtype = "longrope"
    p["rope_type"] = rtype
    return p


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def default_device() -> str:
    """Where the served model computes its RoPE tables (CUDA when present).
    GPU and CPU pow() can differ by one float32 ulp, which is ~1e-3 rad of
    angle at position 32k, so the frequencies are computed where the model's
    own rotary embedding computes them."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_inv_freq(rope_type: str, theta: float, rotary_dim: int, p: dict,
                     max_position_embeddings: Optional[int],
                     device: Optional[str] = None) -> Tuple[torch.Tensor, float]:
    """(inv_freq float32 [rotary_dim // 2], attention_factor)."""
    device = device or default_device()
    idx = torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=device).to(torch.float32)
    base_inv = 1.0 / (theta ** (idx / rotary_dim))
    if rope_type == "default":
        return base_inv, 1.0
    if rope_type == "linear":
        return base_inv / float(p["factor"]), 1.0
    if rope_type == "llama3":
        factor = float(p["factor"])
        lo = float(p["low_freq_factor"])
        hi = float(p["high_freq_factor"])
        old_ctx = float(p.get("original_max_position_embeddings") or max_position_embeddings)
        low_wl, high_wl = old_ctx / lo, old_ctx / hi
        wl = 2 * math.pi / base_inv
        smooth = (old_ctx / wl - lo) / (hi - lo)
        mid = (1 - smooth) * base_inv / factor + smooth * base_inv
        inv = torch.where(wl > low_wl, base_inv / factor, base_inv)
        is_mid = (wl >= high_wl) & (wl <= low_wl)
        return torch.where(is_mid, mid, inv), 1.0
    if rope_type == "yarn":
        factor = p.get("factor")
        orig = p.get("original_max_position_embeddings") or max_position_embeddings
        if factor is None:
            factor = max_position_embeddings / orig
        factor = float(factor)
        att = p.get("attention_factor")
        if att is None:
            ms, msa = p.get("mscale"), p.get("mscale_all_dim")
            att = (_yarn_mscale(factor, ms) / _yarn_mscale(factor, msa)) if (ms and msa) \
                else _yarn_mscale(factor)
        beta_fast = p.get("beta_fast") or 32
        beta_slow = p.get("beta_slow") or 1

        def corr_dim(rot):
            return (rotary_dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(theta))

        low, high = corr_dim(beta_fast), corr_dim(beta_slow)
        if p.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, rotary_dim - 1)
        if low == high:
            high += 0.001
        ramp = ((torch.arange(rotary_dim // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0, 1)
        extrap = 1 - ramp
        pos_freqs = theta ** (idx / rotary_dim)
        inv = (1.0 / (factor * pos_freqs)) * (1 - extrap) + (1.0 / pos_freqs) * extrap
        return inv, float(att)
    raise ValueError(f"RoPE type {rope_type!r} is not position-only; cannot reuse KV across offsets")


# ------------------------------------------------- bucketed dynamic NTK
#
# HF dynamic NTK: base theta(T) = theta * ((s*T/L) - (s-1)) ** (d/(d-2)) for
# total length T > L, plain theta for T <= L. KV is a function of T, so it
# cannot be reused across lengths. Bucketed: each request gets ONE bucket from
# its maximum length (prompt + max_new_tokens), fixed for its lifetime; the
# bucket's base is theta(edge). Bucket 0 is T <= L (plain RoPE); buckets 1..N
# have geometric edges over (L, s*L]. Within a bucket the rotation is
# position-only, so KV reuse between requests of the same bucket is exact.
# SGLANG_ROPE_DYNAMIC_BUCKETS=N (N >= 1) turns it on for rope_type=dynamic
# models; 0/unset keeps dynamic NTK refused for splicing.

def dynamic_buckets_requested() -> int:
    import os
    try:
        return max(0, int(os.environ.get("SGLANG_ROPE_DYNAMIC_BUCKETS", "0")))
    except ValueError:
        return 0


def dynamic_frozen_requested() -> bool:
    """SGLANG_ROPE_DYNAMIC_FROZEN=1 (and no buckets): treat a dynamic-NTK model as
    plain RoPE with SGLang's frozen max-length base, so splicing is allowed."""
    import os
    return os.environ.get("SGLANG_ROPE_DYNAMIC_FROZEN", "0") == "1" and dynamic_buckets_requested() == 0


class NtkBuckets:
    def __init__(self, theta: float, L: int, factor: float, rotary_dim: int, n: int):
        self.theta, self.L, self.s, self.d, self.n = float(theta), int(L), float(factor), int(rotary_dim), int(n)
        self.edges = tuple([self.L] + [int(round(self.L * self.s ** (k / n))) for k in range(1, n + 1)])

    @property
    def num(self) -> int:
        return len(self.edges)

    def theta_at(self, T: int) -> float:
        if T <= self.L:
            return self.theta
        return self.theta * ((self.s * T / self.L) - (self.s - 1)) ** (self.d / (self.d - 2))

    def bucket_of(self, T: int) -> int:
        for b, e in enumerate(self.edges):
            if T <= e:
                return b
        return len(self.edges) - 1

    def theta_of(self, b: int) -> float:
        return self.theta_at(self.edges[b])


def ntk_buckets(spec: Optional["RopeSpec"]) -> Optional[NtkBuckets]:
    if spec is None or spec.rope_type != "dynamic_bucketed":
        return None
    p = dict(spec.params)
    return _ntk_cached(spec.theta, int(p.get("original_max_position_embeddings") or p["buckets"][0]),
                       float(p.get("factor") or 1.0), spec.rotary_dim, len(p["buckets"]) - 1)


@functools.lru_cache(maxsize=8)
def _ntk_cached(theta, L, s, d, n):
    return NtkBuckets(theta, L, s, d, n)


@functools.lru_cache(maxsize=64)
def bucket_spec(spec: "RopeSpec", b: int) -> "RopeSpec":
    """Plain-RoPE spec for bucket b of a bucketed dynamic-NTK model."""
    nb = ntk_buckets(spec)
    th = nb.theta_of(b)
    inv, _ = compute_inv_freq("default", th, spec.rotary_dim, {}, None)
    return RopeSpec("default", th, spec.head_dim, spec.rotary_dim, spec.is_neox,
                    tuple(inv.to(torch.float32).tolist()), 1.0)


def rope_spec_from_config(hf_config, device: Optional[str] = None) -> RopeSpec:
    text_cfg = getattr(hf_config, "text_config", None) or hf_config
    p = _rope_params(text_cfg)
    rtype = p["rope_type"]
    theta = float(p.get("rope_theta") or 10000.0)
    head_dim = getattr(text_cfg, "head_dim", None) or (
        text_cfg.hidden_size // text_cfg.num_attention_heads)
    prf = float(p.get("partial_rotary_factor") or 1.0)
    rotary_dim = int(head_dim * prf)
    is_neox = bool(getattr(text_cfg, "rope_is_neox_style", True))
    max_pos = getattr(text_cfg, "max_position_embeddings", None)
    keep = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings",
            "beta_fast", "beta_slow", "mscale", "mscale_all_dim", "attention_factor", "truncate")
    params = tuple((k, p[k]) for k in keep if p.get(k) is not None)
    if rtype == "dynamic" and dynamic_buckets_requested() > 0:
        L = int(p.get("original_max_position_embeddings") or max_pos)
        nb = NtkBuckets(theta, L, float(p.get("factor") or 1.0), rotary_dim, dynamic_buckets_requested())
        inv, _ = compute_inv_freq("default", theta, rotary_dim, {}, None, device)
        return RopeSpec("dynamic_bucketed", theta, head_dim, rotary_dim, is_neox,
                        tuple(inv.to(torch.float32).tolist()), 1.0,
                        params + (("buckets", nb.edges),))
    if rtype == "dynamic" and dynamic_frozen_requested():
        # SGLang's own DynamicNTKScalingRotaryEmbedding (rope_variant.py) runs every
        # request with ONE base, the dynamic-NTK base at max_len = s * L, as vLLM (and
        # EPIC, built on it) do. Under that base RoPE is position-only, so reuse is
        # exact for the served model; this spec lets the copy path rotate with it.
        # Baseline for results/rope/ntk_e2e.md, not a dynamic-NTK implementation.
        s = float(p.get("factor") or 1.0)
        L = int(max_pos)
        th = theta * ((s * (L * s) / L) - (s - 1)) ** (rotary_dim / (rotary_dim - 2))
        inv, _ = compute_inv_freq("default", th, rotary_dim, {}, None, device)
        return RopeSpec("default", th, head_dim, rotary_dim, is_neox,
                        tuple(inv.to(torch.float32).tolist()), 1.0, params)
    if rtype in LENGTH_DEPENDENT_TYPES:
        return RopeSpec(rtype, theta, head_dim, rotary_dim, is_neox, (), 1.0, params)
    if rtype not in SUPPORTED_TYPES:
        raise ValueError(f"unknown rope_type {rtype!r}")
    inv, att = compute_inv_freq(rtype, theta, rotary_dim, p, max_pos, device)
    return RopeSpec(rtype, theta, head_dim, rotary_dim, is_neox,
                    tuple(inv.to(torch.float32).tolist()), float(att), params)


def splice_supported(spec: Optional[RopeSpec]) -> Tuple[bool, str]:
    if spec is not None and spec.rope_type == "dynamic_bucketed":
        return True, ""  # exact within a bucket; slots are tagged, reuse is bucket-local
    if spec is None:
        return False, ("the served model's RoPE could not be derived from its config "
                       "(unsupported rope_type); mid-prompt splicing is disabled")
    if spec.length_dependent:
        return False, (f"rope_type={spec.rope_type!r} picks RoPE frequencies from the total "
                       f"prompt length, so KV computed under one prompt cannot be reused exactly "
                       f"at another offset or length; mid-prompt splicing is disabled")
    return True, ""


def inplace_supported(spec: RopeSpec) -> Tuple[bool, str]:
    ok, why = splice_supported(spec)
    if not ok:
        return ok, why
    if spec.rope_type == "dynamic_bucketed":
        return False, ("bucketed dynamic NTK picks theta per request; FlashInfer's fused RoPE "
                       "takes one theta per batch, so the copy path is used")
    if spec.fused_rope_scale is None:
        return False, (f"FlashInfer's fused in-attention RoPE computes theta^(-2i/d)/scale over the "
                       f"full head dim and cannot express {spec.describe()}; run with "
                       f"SGLANG_DAG_INPLACE_SHARE=0 (copy path rotates moved spans with this "
                       f"model's own frequencies)")
    return True, ""


# ---------------------------------------------------------------- rotation

def _cos_sin(pos: torch.Tensor, spec: RopeSpec, device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = spec.inv_freq_tensor(device)
    ang = pos.to(device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, spec: RopeSpec) -> torch.Tensor:
    """x: [n, heads, head_dim] float32; cos/sin: [n, rotary_dim // 2]."""
    rd = spec.rotary_dim
    rot, rest = x[..., :rd], x[..., rd:]
    c, s = cos[:, None, :], sin[:, None, :]
    if spec.is_neox:
        x1, x2 = rot[..., : rd // 2], rot[..., rd // 2:]
        out = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    else:
        x1, x2 = rot[..., 0::2], rot[..., 1::2]
        out = torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)
    return torch.cat((out, rest), dim=-1) if rest.numel() else out


def apply_rope(x: torch.Tensor, positions: torch.Tensor, spec: RopeSpec) -> torch.Tensor:
    """Rotate pre-RoPE x [n, heads, head_dim] to absolute positions (with the
    attention factor, as the model does). Math in float32."""
    squeeze = x.dim() == 2
    if squeeze:
        x = x[:, None, :]
    cos, sin = _cos_sin(positions, spec, x.device)
    out = _rotate(x.float(), cos * spec.attention_factor, sin * spec.attention_factor, spec)
    out = out.to(x.dtype)
    return out[:, 0] if squeeze else out


def _cos_sin_shift(delta: torch.Tensor, p_old: Optional[torch.Tensor], spec: RopeSpec, device):
    """cos/sin of the shift angle. With p_old, the angle is
    fl(p_new * w) - fl(p_old * w): exactly the difference between the float32
    angles the model itself uses at the two positions, so a moved key gets
    the same rotation as a fresh one (fl(delta * w) differs from it by up to
    one float32 ulp of p * w, ~4e-3 rad at p = 32k)."""
    if p_old is None:
        return _cos_sin(delta, spec, device)
    inv = spec.inv_freq_tensor(device)
    p_old = p_old.to(device).reshape(-1)
    a_new = (p_old + delta).to(torch.float32)[:, None] * inv[None, :]
    a_old = p_old.to(torch.float32)[:, None] * inv[None, :]
    ang = a_new.double() - a_old.double()  # exact: both operands are float32 values
    return ang.cos().float(), ang.sin().float()


def rotate_by_delta(k: torch.Tensor, delta: torch.Tensor, spec: RopeSpec,
                    p_old: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Move post-RoPE keys by delta positions: R(delta) . k. Pure rotation:
    the attention factor is already in k and must not be applied twice.
    k: [n, heads, head_dim] or [n, head_dim], or with a leading layer dim
    [layers, n, heads, head_dim] (one rotation for all layers). p_old (the
    positions the keys were cached at), when given, makes the rotation match
    a fresh computation at p_old + delta to float32 rounding. Math in
    float32; tokens with delta == 0 come back bit-identical."""
    squeeze = k.dim() == 2
    if squeeze:
        k = k[:, None, :]
    delta = delta.to(k.device).reshape(-1)
    cos, sin = _cos_sin_shift(delta, p_old, spec, k.device)
    if k.dim() == 4:  # [layers, n, h, d] -> rotate as [layers * n, h, d]
        nl = k.shape[0]
        flat = k.reshape(-1, *k.shape[2:])
        out = _rotate(flat.float(), cos.repeat(nl, 1), sin.repeat(nl, 1), spec)
        out = out.to(k.dtype).view_as(k)
        return torch.where((delta == 0)[None, :, None, None], k, out)
    out = _rotate(k.float(), cos, sin, spec).to(k.dtype)
    out = torch.where((delta == 0)[:, None, None], k, out)
    return out[:, 0] if squeeze else out


def rotate_across(k: torch.Tensor, p_old: torch.Tensor, spec_b1: RopeSpec,
                  p_new: torch.Tensor, spec_b2: RopeSpec) -> torch.Tensor:
    """Move post-RoPE keys cached at p_old under spec_b1 (the donor's NTK
    bucket) to p_new under spec_b2 (the reader's): undo R1(p_old), apply
    R2(p_new). The angle is fl(p_new * w2) - fl(p_old * w1) in float64, the
    exact difference of the float32 angles the model uses for each, as in
    rotate_by_delta. Keys carry the donor's attention factor; it is replaced
    by the reader's (both 1 for NTK buckets). Values need no change.
    Shapes as rotate_by_delta ([n, h, d], [n, d] or [layers, n, h, d]).
    With spec_b1 == spec_b2 this equals rotate_by_delta(k, p_new - p_old,
    spec_b1, p_old) bit for bit."""
    if spec_b1.rotary_dim != spec_b2.rotary_dim or spec_b1.is_neox != spec_b2.is_neox:
        raise ValueError("rotate_across: specs differ in rotary_dim / layout")
    squeeze = k.dim() == 2
    if squeeze:
        k = k[:, None, :]
    dev = k.device
    p_old = p_old.to(dev).reshape(-1)
    p_new = p_new.to(dev).reshape(-1)
    a_old = p_old.to(torch.float32)[:, None] * spec_b1.inv_freq_tensor(dev)[None, :]
    a_new = p_new.to(torch.float32)[:, None] * spec_b2.inv_freq_tensor(dev)[None, :]
    ang = a_new.double() - a_old.double()  # exact: both operands are float32 values
    cos, sin = ang.cos().float(), ang.sin().float()
    if spec_b2.attention_factor != spec_b1.attention_factor:
        r = spec_b2.attention_factor / spec_b1.attention_factor
        cos, sin = cos * r, sin * r
    # unchanged tokens: same rotation at the same position
    keep = (p_new == p_old) if spec_b1 == spec_b2 else torch.zeros_like(p_new, dtype=torch.bool)
    if k.dim() == 4:  # [layers, n, h, d] -> rotate as [layers * n, h, d]
        nl = k.shape[0]
        flat = k.reshape(-1, *k.shape[2:])
        out = _rotate(flat.float(), cos.repeat(nl, 1), sin.repeat(nl, 1), spec_b2)
        out = out.to(k.dtype).view_as(k)
        return torch.where(keep[None, :, None, None], k, out)
    out = _rotate(k.float(), cos, sin, spec_b2).to(k.dtype)
    out = torch.where(keep[:, None, None], k, out)
    return out[:, 0] if squeeze else out


# ---------------------------------------------------------- model registry

_MODEL_SPEC: Optional[RopeSpec] = None


def set_model_rope_spec(hf_config) -> Optional[RopeSpec]:
    global _MODEL_SPEC
    try:
        _MODEL_SPEC = rope_spec_from_config(hf_config)
        logger.info(f"InfixCache RoPE: {_MODEL_SPEC.describe()}")
    except Exception as e:  # unknown variants: splicing code will refuse
        logger.warning(f"InfixCache RoPE: could not build rotation from config ({e})")
        _MODEL_SPEC = None
    return _MODEL_SPEC


def get_model_rope_spec() -> Optional[RopeSpec]:
    return _MODEL_SPEC


# ------------------------------------------- bucketed NTK: requests and slots

def request_bucket(req) -> int:
    """The request's NTK bucket, from its maximum length (prompt +
    max_new_tokens), fixed at first use for the request's lifetime."""
    b = getattr(req, "_rope_bucket", None)
    if b is None:
        nb = ntk_buckets(_MODEL_SPEC)
        if nb is None:
            b = 0
        else:
            mnt = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None) or 0
            b = nb.bucket_of(len(req.origin_input_ids) + int(mnt))
        req._rope_bucket = b
    return b


def request_spec(req) -> Optional[RopeSpec]:
    """Rotation the request's KV was computed with (copy-path moves use it)."""
    if ntk_buckets(_MODEL_SPEC) is None:
        return _MODEL_SPEC
    return bucket_spec(_MODEL_SPEC, request_bucket(req))


_SLOT_BUCKET: Optional[torch.Tensor] = None  # KV slot -> bucket it was computed in


def _slot_table(size_hint: int, device) -> torch.Tensor:
    global _SLOT_BUCKET
    if _SLOT_BUCKET is None or _SLOT_BUCKET.numel() < size_hint:
        new = torch.full((max(size_hint, 1),), -1, dtype=torch.int16, device=device)
        if _SLOT_BUCKET is not None:
            new[: _SLOT_BUCKET.numel()] = _SLOT_BUCKET.to(device)
        _SLOT_BUCKET = new
    return _SLOT_BUCKET


def bucket_positions(forward_batch, reqs, pool_size: int) -> None:
    """Bucketed dynamic NTK: shift each request's RoPE positions into its
    bucket's rows of the rotary table, and tag the KV slots it writes."""
    nb = ntk_buckets(_MODEL_SPEC)
    if nb is None or not reqs or forward_batch.positions is None:
        return
    pos = forward_batch.positions
    stride = nb.edges[-1]
    buckets = [request_bucket(r) for r in reqs]
    if forward_batch.forward_mode.is_decode():
        counts = [1] * len(reqs)
    else:
        counts = list(forward_batch.extend_seq_lens_cpu)
    if sum(counts) != pos.numel():
        return  # padded / speculative layouts: not supported, leave unbucketed
    per_tok = torch.repeat_interleave(torch.tensor(buckets, dtype=torch.int64),
                                      torch.tensor(counts, dtype=torch.int64)).to(pos.device)
    if any(buckets):
        forward_batch.positions = pos + per_tok.to(pos.dtype) * stride
    loc = forward_batch.out_cache_loc
    if loc is not None and loc.numel() == per_tok.numel():
        _slot_table(pool_size + 1, loc.device)[loc.long()] = per_tok.to(torch.int16)


def tag_slots(slots: torch.Tensor, bucket: int) -> None:
    if ntk_buckets(_MODEL_SPEC) is None or _SLOT_BUCKET is None:
        return
    _SLOT_BUCKET[slots.long().to(_SLOT_BUCKET.device)] = int(bucket)


def bucket_match_len(req, slots: torch.Tensor) -> int:
    """Length of the leading run of `slots` computed in the request's bucket
    (all of them when bucketing is off)."""
    if ntk_buckets(_MODEL_SPEC) is None or slots is None or slots.numel() == 0:
        return 0 if slots is None else int(slots.numel())
    if _SLOT_BUCKET is None:
        return 0
    tags = _SLOT_BUCKET[slots.long().to(_SLOT_BUCKET.device)]
    bad = (tags != request_bucket(req)).nonzero()
    return int(slots.numel()) if bad.numel() == 0 else int(bad[0, 0])


# ------------------------------------- bucketed NTK: reuse across buckets
#
# SGLANG_ROPE_CROSS_BUCKET_MAX_GAP=k (default 0 = off): a span computed in
# NTK bucket b1 may be reused by a reader in bucket b2 with |b1 - b2| <= k.
# Its keys are re-rotated from b1's frequencies at the donor position to
# b2's at the reader position (rotate_across); values are reused as they
# are (the residual drift Part B of results/rope/cross_bucket.md measures).
# Such hits always take the copy path (own slots, tagged b2), never sharing.
# SGLANG_ROPE_CROSS_BUCKET_DEBUG_DONOR_FREQ=1 (ablation): rotate them with the
# donor's frequencies instead (position shift only), to show the frequency
# change is needed.

def cross_bucket_max_gap() -> int:
    import os
    try:
        return max(0, int(os.environ.get("SGLANG_ROPE_CROSS_BUCKET_MAX_GAP", "0")))
    except ValueError:
        return 0


def cross_bucket_upward_only() -> bool:
    """SGLANG_ROPE_CROSS_BUCKET_UPWARD_ONLY=1: only donors from a LOWER bucket
    (a shorter request's span read by a longer one). Offline (Part B of
    results/rope/cross_bucket.md) that direction stayed ~98.5% top-1 at every
    gap, while donors from a higher bucket degraded with the gap."""
    import os
    return os.environ.get("SGLANG_ROPE_CROSS_BUCKET_UPWARD_ONLY", "0") == "1"


def cross_bucket_allowed(b1: int, b2: int) -> bool:
    """May a reader in bucket b2 reuse KV computed in bucket b1 (b1 != b2)?"""
    gap = cross_bucket_max_gap()
    if b1 < 0 or b1 == b2 or abs(b1 - b2) > gap:
        return False
    return b1 < b2 or not cross_bucket_upward_only()


def cross_bucket_donor(req, slots: torch.Tensor) -> Optional[int]:
    """The bucket `slots` were computed in, when they may be reused across
    buckets by `req`: every slot in one bucket other than the request's, at
    most SGLANG_ROPE_CROSS_BUCKET_MAX_GAP away (and lower, under
    SGLANG_ROPE_CROSS_BUCKET_UPWARD_ONLY). None otherwise."""
    if cross_bucket_max_gap() <= 0 or ntk_buckets(_MODEL_SPEC) is None or _SLOT_BUCKET is None:
        return None
    if slots is None or slots.numel() == 0:
        return None
    tags = _SLOT_BUCKET[slots.long().to(_SLOT_BUCKET.device)]
    b1 = int(tags[0])
    if not cross_bucket_allowed(b1, request_bucket(req)) or not bool((tags == b1).all()):
        return None
    return b1


CROSS_BUCKET_STATS = {"copies": 0, "copied_tokens": 0}


def cross_bucket_summary(copies) -> dict:
    """Per-request totals from (q_off, tokens, donor_bucket) copy records.
    A scheduling round can be redone (the request re-matched before its
    prefill ran), copying the same positions again, so a span is identified
    by its query offset (the last copy wins, as dag_splice.spliced_tokens)
    and tokens are the union of covered positions."""
    last = {}
    for q, n, b1 in copies:
        last[int(q)] = (int(n), int(b1))
    cover, gaps = [], {}
    for q in sorted(last):
        n, b1 = last[q]
        cover.append((q, q + n))
        gaps[b1] = gaps.get(b1, 0) + 1
    tokens, end = 0, -1
    for a, b in cover:  # union of [a, b)
        if b > end:
            tokens += b - max(a, end)
            end = b
    return {"splices": len(last), "tokens": tokens, "by_donor_bucket": gaps}


def note_cross_bucket(req, b1: int, n: int, q_off: int) -> None:
    """Record one cross-bucket copy of n tokens at query offset q_off."""
    CROSS_BUCKET_STATS["copies"] += 1
    CROSS_BUCKET_STATS["copied_tokens"] += int(n)
    copies = getattr(req, "cross_bucket_copies", None)
    if copies is None:
        copies = req.cross_bucket_copies = []
    copies.append((int(q_off), int(n), int(b1)))
    import os
    path = os.environ.get("SGLANG_ROPE_CROSS_BUCKET_LOG")
    if path:  # one JSON line per copy; summarize per rid with cross_bucket_summary
        import json
        with open(path, "a") as f:
            f.write(json.dumps({"rid": str(getattr(req, "rid", "")), "q_off": int(q_off),
                                "donor_bucket": int(b1), "reader_bucket": request_bucket(req),
                                "tokens": int(n)}) + "\n")
