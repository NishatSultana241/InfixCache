"""Per-NTK-bucket key spaces for the C++ DAG radix tree (bucketed dynamic NTK).

Under SGLANG_ROPE_DYNAMIC_BUCKETS a request's KV is exact only for readers of
the same NTK bucket. The C++ tree identifies KV by token ids alone (it ignores
extra_key), so identical tokens computed in two buckets would be deduplicated
into one node. BucketNamespacedTree wraps the tree: token ids going IN (insert,
prefix match, infix match, walk plan) are shifted to id + bucket * OFFSET, and
token ids coming OUT (node_tokens, ancestor_tokens) are shifted back, so the
rest of the code keeps comparing raw ids. Each bucket therefore lives in its
own key space; bucket 0 (lengths within the trained context) is unshifted, so
it is byte-identical to the unwrapped tree.

The current bucket is set per request at each entry point (set_bucket):
ScheduleBatch/Req.init_next_round_input, RadixCacheCpp.cache_finished_req /
cache_unfinished_req / match_prefix, and dag_splice.apply_splice.
"""

OFFSET = 1 << 20  # above every vocabulary in use (Llama-3: 128,256 ids)


class BucketNamespacedTree:
    def __init__(self, tree):
        self._t = tree
        self.bucket = 0

    def set_bucket(self, b: int):
        self.bucket = int(b or 0)

    def __getattr__(self, name):
        return getattr(self._t, name)

    # ---- token ids in
    def _ns(self, toks):
        b = self.bucket
        if not b:
            return toks
        off = b * OFFSET
        return [int(t) + off for t in toks]

    def match_prefix(self, prefix, *a, **k):
        return self._t.match_prefix(self._ns(prefix), *a, **k)

    def walk_plan(self, tokens, *a, **k):
        return self._t.walk_plan(self._ns(tokens), *a, **k)

    def match_infix(self, tokens, *a, **k):
        return self._t.match_infix(self._ns(tokens), *a, **k)

    def match_infix_count(self, tokens, *a, **k):
        return self._t.match_infix_count(self._ns(tokens), *a, **k)

    def qpos_heads(self, key, *a, **k):  # returns lengths only
        return self._t.qpos_heads(self._ns(key), *a, **k)

    def writing_through(self, key, *a, **k):
        return self._t.writing_through(self._ns(key), *a, **k)

    # ---- token ids out
    @staticmethod
    def _strip(toks):
        if toks and max(toks) >= OFFSET:
            return [int(t) % OFFSET for t in toks]
        return toks

    def node_tokens(self, *a, **k):
        return self._strip(self._t.node_tokens(*a, **k))

    def ancestor_tokens(self, *a, **k):
        return self._strip(self._t.ancestor_tokens(*a, **k))


def set_request_bucket(tree, req):
    """Point a (possibly namespaced) tree at the request's NTK bucket."""
    if isinstance(tree, BucketNamespacedTree):
        from sglang.srt.layers.rotary_embedding.rope_spec import request_bucket
        tree.set_bucket(request_bucket(req) if req is not None else 0)


# ------------------------------------------------ reuse across NTK buckets
#
# SGLANG_ROPE_CROSS_BUCKET_MAX_GAP=k > 0 (rope_spec.cross_bucket_max_gap):
# after the reader's own plan (walk_plan in its bucket's key space), every
# COMPUTE run of that plan is a miss. Those runs are looked up again in the
# key spaces of buckets b +- 1, then b +- 2, ... up to b +- k (nearest first,
# lower bucket first at equal distance; only lower buckets under
# SGLANG_ROPE_CROSS_BUCKET_UPWARD_ONLY); each hit fills what is still
# missing. A neighbour bucket contributes both its contiguous prefix match
# (owner node found by its slots, which SGLANG_DAG_SAFE_INSERT records) and
# its walk_plan REUSE runs. The merged plan keeps the walk_plan format, so
# the fold / gap / repair machinery (question-position budgets included)
# treats these runs like any other; _materialize_reuse_span recognises the
# donor's bucket from the slot tags and copies + re-rotates the keys.
# The reader's own prefix and its own REUSE runs are never replaced.

def _bucket_reuse_runs(tree, tokens, min_reuse, skip_dag_hop):
    """(q_off, length, node_id, node_off) runs reusable in the tree's
    current key space: its contiguous prefix, then walk_plan's REUSE runs."""
    import torch
    runs = []
    vec, _, _, _, _ = tree.match_prefix(tokens, skip_dag_hop)
    if vec:
        merged = torch.cat([t.reshape(-1) for t in vec])
        p, end = 0, int(merged.numel())
        while p < end:
            owner, off = tree.slot_owner_of(int(merged[p]))
            if owner == 0:
                break
            nd = tree.node_device_indices(owner)
            run = min(end - p, int(nd.numel()) - int(off))
            if run <= 0 or not torch.equal(nd[off:off + run].to(merged.device).long(),
                                           merged[p:p + run].long()):
                break
            runs.append((p, run, int(owner), int(off)))
            p += run
    for kind, q, ln, node, off in tree.walk_plan(tokens, min_reuse, skip_dag_hop):
        if kind == 1:
            runs.append((int(q), int(ln), int(node), int(off)))
    return runs


def _fill_holes(holes, runs, min_reuse, page_size):
    """Clip runs into holes ([a, b) intervals). Returns (pieces, holes left);
    pieces are (q_off, length, node_id, node_off), page-aligned, >= min_reuse."""
    pieces = []
    for q, ln, node, off in runs:
        left = []
        for a, b in holes:
            lo, hi = max(a, q), min(b, q + ln)
            lo = -(-lo // page_size) * page_size
            n = (hi - lo) // page_size * page_size
            if n < max(min_reuse, 1):
                left.append((a, b))
                continue
            pieces.append((lo, n, node, off + (lo - q)))
            if lo > a:
                left.append((a, lo))
            if lo + n < b:
                left.append((lo + n, b))
        holes = left
    return pieces, holes


def cross_bucket_plan(tree, req, tokens, plan, min_reuse, skip_dag_hop=False, page_size=1):
    """The reader's walk_plan with its misses filled from neighbouring NTK
    buckets (see above). Returns `plan` itself, untouched, when the feature is
    off (SGLANG_ROPE_CROSS_BUCKET_MAX_GAP=0), the tree is not namespaced, or
    nothing is found."""
    from sglang.srt.layers.rotary_embedding.rope_spec import (
        cross_bucket_allowed, cross_bucket_max_gap, get_model_rope_spec, ntk_buckets,
        request_bucket)
    gap = cross_bucket_max_gap()
    if gap <= 0 or not isinstance(tree, BucketNamespacedTree):
        return plan
    nb = ntk_buckets(get_model_rope_spec())
    if nb is None:
        return plan
    holes = [(int(q), int(q) + int(ln)) for kind, q, ln, *_ in plan
             if kind != 1 and int(ln) >= min_reuse]
    if not holes:
        return plan
    b = request_bucket(req)
    order = [b2 for d in range(1, gap + 1) for b2 in (b - d, b + d)
             if 0 <= b2 < nb.num and cross_bucket_allowed(b2, b)]
    found = []
    try:
        for b2 in order:
            if not holes:
                break
            tree.set_bucket(b2)
            pieces, holes = _fill_holes(
                holes, _bucket_reuse_runs(tree, tokens, min_reuse, skip_dag_hop),
                min_reuse, page_size)
            found.extend(pieces)
    finally:
        tree.set_bucket(b)
    if not found:
        return plan
    found.sort()
    out = []
    for seg in plan:
        kind, q, ln = int(seg[0]), int(seg[1]), int(seg[2])
        if kind == 1:
            out.append(tuple(seg))
            continue
        p, end = q, q + ln
        for fq, fl, fn, fo in found:
            if fq < q or fq >= end:
                continue
            if fq > p:
                out.append((0, p, fq - p, 0, 0))
            out.append((1, fq, fl, fn, fo))
            p = fq + fl
        if p < end:
            out.append((0, p, end - p, 0, 0))
    return out
