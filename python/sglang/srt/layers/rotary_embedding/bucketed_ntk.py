"""Bucketed dynamic-NTK rotary embedding (SGLANG_ROPE_DYNAMIC_BUCKETS=N).

One cos/sin table per NTK bucket (rope_spec.NtkBuckets: bucket 0 = plain
theta for lengths <= L, buckets 1..N = theta(edge) for geometric edges over
(L, s*L]), concatenated: rows [b * stride, (b + 1) * stride) hold bucket b.
ForwardBatch adds b * stride to every position of a request in bucket b
(rope_spec.bucket_position_offsets), so the ordinary RotaryEmbedding forward
picks the request's bucket with no kernel change. Each request's bucket is
fixed for its lifetime, so its rotation is position-only and its KV can be
reused exactly by any request of the same bucket.
"""

import torch

from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.rope_spec import NtkBuckets


class BucketedDynamicNTKRotaryEmbedding(RotaryEmbedding):
    def __init__(self, head_size, rotary_dim, max_position_embeddings, base, is_neox_style,
                 scaling_factor, dtype, n_buckets):
        self.scaling_factor = float(scaling_factor)
        self.buckets = NtkBuckets(base, max_position_embeddings, scaling_factor, rotary_dim, n_buckets)
        self.stride = self.buckets.edges[-1]
        super().__init__(head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype)

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        t = torch.arange(self.stride, dtype=torch.float)
        parts = []
        for b in range(self.buckets.num):
            inv_freq = self._compute_inv_freq(self.buckets.theta_of(b))
            freqs = torch.einsum("i,j -> ij", t.to(inv_freq.device), inv_freq)
            parts.append(torch.cat((freqs.cos(), freqs.sin()), dim=-1))
        return torch.cat(parts, dim=0)

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        # the table is fixed-size (num buckets * stride); never extend it
        return
