# ============================================================================
# hkvd_fold.py  —  inline HKVD-based selective fold (no oracle, no offline file)
#
# Two-phase, per request, at schedule/prepare time:
#   Phase A (cheap select): run ONLY layer 0 over the infix tokens, compare
#       fresh layer-0 V against the cached (stale) layer-0 V at the donor slots,
#       score per-token deviation, pick top-k (k = frac * run_len).
#   Phase B (fold): alias the cached KV for the (run_len - k) LOW-deviation
#       tokens (zero-copy reuse) and leave the k HIGH-deviation tokens OUT of
#       the fold so normal prefill recomputes them against the real context.
#
# This is CacheBlend's selector (layer-0 deviation) applied to YOUR infix runs.
# ============================================================================

import os
import torch


def _value_buffer(pool, layer_id):
    for name in ("get_value_buffer", "get_v_buffer"):
        fn = getattr(pool, name, None)
        if fn is not None:
            return fn(layer_id)
    fn = getattr(pool, "get_kv_buffer", None)
    if fn is not None:
        kv = fn(layer_id)
        return kv[1] if isinstance(kv, (tuple, list)) else kv
    return None


@torch.no_grad()
def hkvd_select_layer0(model_runner, forward_batch, infix_rotate, frac_fn):
    """
    Phase A — cheap selection.

    Runs a layer-0-only forward over the current extend tokens, then for each
    infix run computes cosine-distance V-deviation between the freshly computed
    layer-0 V (at the run's fresh rows) and the cached layer-0 V (at the donor
    slots). Returns: dict run_id -> set(local_recompute_idx).

    frac_fn(run_len, ins_off) -> fraction in [0,1] (your predict_budget).

    NOTE: requires the model to expose a layer-0-only forward. Most SGLang
    models don't out of the box, so we approximate it by reading layer-0's V
    from the pool AFTER the normal forward has written it — which is fine here
    because selection is the only thing we need and layer-0 V is cheap/stable.
    If you have a true single-layer entrypoint, swap it in at the marked line.
    """
    pool = model_runner.token_to_kv_pool
    dev = model_runner.device

    # cached (stale) layer-0 V per run, snapshotted BEFORE any write
    buf0 = _value_buffer(pool, 0)
    if buf0 is None:
        return {}

    pref_lens = forward_batch.extend_prefix_lens
    if hasattr(pref_lens, "tolist"):
        pref_lens = pref_lens.tolist()
    ext_lens = forward_batch.extend_seq_lens
    if hasattr(ext_lens, "tolist"):
        ext_lens = ext_lens.tolist()
    row_start, acc = [0] * len(ext_lens), 0
    for r in range(len(ext_lens)):
        row_start[r] = acc
        acc += int(ext_lens[r])

    # snapshot stale donor V (layer 0) before the forward overwrites anything
    snaps = []
    for run_id, (cached_idx, q_off, ins_off, row) in enumerate(infix_rotate):
        cv = buf0[cached_idx.to(dev)]
        if cv.dim() == 3:
            cv = cv.reshape(cv.shape[0], -1)
        snaps.append(cv.detach().float().clone())

    # ── run the (layer-0) forward ──
    # >>> If you have a true single-layer forward, call it here instead. <
    # Fallback: a full forward; we only READ layer-0 V from it for selection.
    ret, _ = model_runner.forward_extend(forward_batch, skip_attn_backend_init=False)

    ocl = forward_batch.out_cache_loc
    selection = {}
    for run_id, (cached_idx, q_off, ins_off, row) in enumerate(infix_rotate):
        n = cached_idx.numel()
        base = row_start[int(row)] + (int(q_off) - int(pref_lens[int(row)]))
        if base < 0 or base + n > ocl.numel():
            selection[run_id] = set()      # can't map → recompute nothing extra
            continue
        fresh_rows = ocl[base:base + n]
        fv = buf0[fresh_rows]
        if fv.dim() == 3:
            fv = fv.reshape(fv.shape[0], -1)
        cvec = snaps[run_id]
        d = 1.0 - torch.nn.functional.cosine_similarity(fv.float(), cvec, dim=-1)
        k = max(1, round(frac_fn(n, int(ins_off)) * n))
        topk = torch.topk(d, min(k, n)).indices.tolist()
        selection[run_id] = set(int(i) for i in topk)
    return selection