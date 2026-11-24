"""
hkvd_rope.py -- Path A: RoPE re-rotation of folded donor K.

Core identity (verified, max err 4e-14 for Qwen2 rotate_half, theta=1e6):
    K_target(p_new) = RoPE(delta) . K_cached(p_old),   delta = p_new - p_old
V is RoPE-invariant -> never shifted here (HKVD recompute fixes V drift).

delta per token = q_off - ins_off, where ins_off is the donor token's ABSOLUTE
position from sequence start (index into the root-to-node device_indices).
"""

import torch


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _cos_sin(delta, head_dim, theta, device, dtype):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    ang = delta.to(torch.float32)[:, None] * inv_freq[None, :]   # [n, hd/2]
    emb = torch.cat((ang, ang), dim=-1)                          # [n, hd]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rope_shift_k(k_cached, delta, theta):
    """
    k_cached : [n, n_kv_heads, head_dim]  cached K (RoPE'd at p_old)
    delta    : [n] long                   p_new - p_old per token
    returns  : K rotated to p_new. Same per-token rotation across all KV heads.
    Tokens with delta==0 are returned bit-identical (proven no-op).
    """
    if k_cached.dim() == 2:                       # [n, head_dim] single head
        k_cached = k_cached[:, None, :]
        squeeze = True
    else:
        squeeze = False
    n, n_heads, head_dim = k_cached.shape
    cos, sin = _cos_sin(delta, head_dim, theta, k_cached.device, k_cached.dtype)
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    out = k_cached * cos + rotate_half(k_cached) * sin
    return out[:, 0, :] if squeeze else out


def key_buffer(kv_pool, layer_id):
    """Mirror of hkvd_probe._value_buffer but for K."""
    for name in ("get_key_buffer", "get_k_buffer"):
        fn = getattr(kv_pool, name, None)
        if fn is not None:
            return fn(layer_id)
    fn = getattr(kv_pool, "get_kv_buffer", None)
    if fn is not None:
        kv = fn(layer_id)
        return kv[0] if isinstance(kv, (tuple, list)) else kv
    return None