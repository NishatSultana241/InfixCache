"""
hkvd_probe.py  --  Step 1: persist the layer-aggregated HKVD selection per run.

BEHAVIOR-NEUTRAL. Reads tensors, prints, and writes a JSONL selection file.
Changes no model output.

Recompute-ratio reporting (added):
  - Per run: "recompute_pct" = k/n  is written into every JSONL line, and shown
    in the [HKVD SEL] log. This is the ground-truth, per-run number.
  - Live sanity only: a process-lifetime cumulative "cum_pct" is printed. It
    RESETS on server restart and is NOT per-dataset; do not report it. Compute
    the headline ratio OFFLINE from the JSONL (token-weighted: sum(k)/sum(n)).

Activate:
    SGLANG_HKVD_LOG=1                      # turn the probe on
    SGLANG_HKVD_PCT=0.20                   # recompute fraction (top-k)
    SGLANG_HKVD_OUT=/path/hkvd_sel.jsonl   # where selections are written
    SGLANG_HKVD_AGG=mean                   # layer aggregation: mean|max|last

Each JSONL line is one infix run:
  {
    "rid": "<request id or ''>",
    "run_q_off": 24,
    "ins_off": 8,
    "n": 64,
    "k": 13,
    "pct": 0.20,                 # configured target fraction (_PCT)
    "recompute_pct": 0.2031,     # REALIZED k/n for THIS run (report this)
    "agg": "mean",
    "local_recompute_idx": [0, 5, 9, ...],
    "abs_recompute_pos":   [24, 29, 33, ...],
    "per_layer_maxdev": [...],
    "mean_dev": 0.13, "max_dev": 0.71
  }

Offline headline number (token-weighted recompute ratio):
    import json
    tot_n = tot_k = 0
    for line in open("hkvd_sel.jsonl"):
        r = json.loads(line)
        if r.get("_smoke"): continue
        tot_n += r["n"]; tot_k += r["k"]
    print(f"recompute ratio = {100*tot_k/tot_n:.2f}%  ({tot_k}/{tot_n} tokens)")
"""

import os
import json
import torch

_ON  = os.environ.get("SGLANG_HKVD_LOG", "0") == "1"
_PCT = float(os.environ.get("SGLANG_HKVD_PCT", "0.20"))
_OUT = os.environ.get("SGLANG_HKVD_OUT", "hkvd_sel.jsonl")
_AGG = os.environ.get("SGLANG_HKVD_AGG", "mean").lower()   # mean | max | last

# ── live sanity counters (process lifetime; RESET on restart; do NOT report) ──
_HKVD_TOT_N = 0   # total folded infix tokens seen
_HKVD_TOT_K = 0   # total tokens selected for recompute

# ── import-time smoke test ───────────────────────────────────────────────────
if _ON:
    try:
        import datetime, os as _os
        with open(_OUT, "a") as _f:
            _f.write(json.dumps({
                "_smoke": True,
                "pid": _os.getpid(),
                "ts": datetime.datetime.now().isoformat(),
                "out": _OUT, "pct": _PCT, "agg": _AGG,
            }) + "\n")
        print(f"[HKVD] probe import OK pid={_os.getpid()} -> {_OUT}")
    except Exception as e:
        print(f"[HKVD] import-time write FAILED for {_OUT}: {e}")


def _value_buffer(kv_pool, layer_id):
    for name in ("get_value_buffer", "get_v_buffer"):
        fn = getattr(kv_pool, name, None)
        if fn is not None:
            return fn(layer_id)
    fn = getattr(kv_pool, "get_kv_buffer", None)
    if fn is not None:
        kv = fn(layer_id)
        return kv[1] if isinstance(kv, (tuple, list)) else kv
    return None


def snapshot_cached_v(kv_pool, num_layers, cached_slots):
    """CLONE stale V at donor slots for every layer BEFORE forward."""
    if not _ON or cached_slots is None or cached_slots.numel() == 0:
        return None
    snaps = []
    for layer_id in range(num_layers):
        buf = _value_buffer(kv_pool, layer_id)
        if buf is None:
            print("[HKVD] no value-buffer accessor on kv pool; cannot snapshot")
            return None
        v = buf[cached_slots]
        if v.dim() == 3:
            v = v.reshape(v.shape[0], -1)
        snaps.append(v.detach().float().clone())
    return snaps


def _per_token_dev(fresh_v, cached_v):
    """Cosine-distance V-deviation per token: [n]."""
    a = fresh_v.float()
    b = cached_v.float()
    return 1.0 - torch.nn.functional.cosine_similarity(a, b, dim=-1)


def hkvd_log(layer_id, fresh_v, cached_v, token_strs=None, tag=""):
    """Per-layer sanity logging (unchanged behavior)."""
    if not _ON:
        return
    if fresh_v is None or cached_v is None:
        print(f"[HKVD L{layer_id}] {tag} SKIP (None tensor)")
        return
    if fresh_v.shape != cached_v.shape:
        print(f"[HKVD L{layer_id}] {tag} SHAPE MISMATCH "
              f"fresh={tuple(fresh_v.shape)} cached={tuple(cached_v.shape)} "
              f"-> index mapping is wrong, fix before trusting anything")
        return
    dev = _per_token_dev(fresh_v, cached_v)
    n = dev.numel()
    k = max(1, round(_PCT * n))
    topk = torch.topk(dev, k).indices.tolist()
    mx, mn = dev.max().item(), dev.mean().item()
    if mx < 1e-4:
        print(f"[HKVD L{layer_id}] {tag} WARNING max_dev~0 "
              f"-> likely comparing fresh-vs-fresh; snapshot stale V BEFORE forward")
    print(f"[HKVD L{layer_id}] {tag} n={n} mean_dev={mn:.4f} max_dev={mx:.4f} "
          f"top{int(_PCT*100)}%_idx={topk[:10]}{'...' if len(topk)>10 else ''}")
    if token_strs is not None and len(token_strs) == n:
        worst = [(i, round(dev[i].item(), 3), repr(token_strs[i])) for i in topk[:8]]
        print(f"          worst tokens: {worst}")


def hkvd_dump_selection(fresh_per_layer, cached_per_layer, run_q_off, ins_off,
                        rid="", token_strs=None, out_path=None):
    """
    Aggregate V-deviation across ALL layers for ONE infix run and append the
    chosen recompute selection (with realized recompute_pct) to the JSONL file.
    """
    if not _ON:
        return None
    if not fresh_per_layer or not cached_per_layer:
        print(f"[HKVD SEL] {rid} SKIP (empty per-layer lists)")
        return None
    L = min(len(fresh_per_layer), len(cached_per_layer))

    devs = []
    per_layer_maxdev = []
    n = None
    for li in range(L):
        fv, cv = fresh_per_layer[li], cached_per_layer[li]
        if fv is None or cv is None or fv.shape != cv.shape:
            print(f"[HKVD SEL] {rid} L{li} shape/None mismatch -> skip run")
            return None
        d = _per_token_dev(fv, cv)            # [n]
        if n is None:
            n = d.numel()
        devs.append(d)
        per_layer_maxdev.append(round(d.max().item(), 4))
    dev_stack = torch.stack(devs, dim=0)      # [L, n]

    if _AGG == "max":
        score = dev_stack.max(dim=0).values
    elif _AGG == "last":
        score = dev_stack[-1]
    else:  # mean
        score = dev_stack.mean(dim=0)

    k = max(1, round(_PCT * n))
    local_idx = torch.topk(score, k).indices.sort().values.tolist()
    abs_pos = [int(run_q_off) + int(i) for i in local_idx]

    # ── realized per-run recompute ratio (the number to report) ──
    recompute_pct = k / n if n else 0.0

    # ── live cumulative sanity counter (NOT for reporting) ──
    global _HKVD_TOT_N, _HKVD_TOT_K
    _HKVD_TOT_N += int(n)
    _HKVD_TOT_K += int(k)
    cum_pct = _HKVD_TOT_K / max(1, _HKVD_TOT_N)

    rec = {
        "rid": str(rid),
        "run_q_off": int(run_q_off),
        "ins_off": int(ins_off),
        "n": int(n),
        "k": int(k),
        "pct": _PCT,
        "recompute_pct": round(recompute_pct, 4),   # realized k/n for THIS run
        "agg": _AGG,
        "local_recompute_idx": local_idx,
        "abs_recompute_pos": abs_pos,
        "per_layer_maxdev": per_layer_maxdev,
        "mean_dev": round(score.mean().item(), 4),
        "max_dev": round(score.max().item(), 4),
    }
    if token_strs is not None and len(token_strs) == n:
        rec["recompute_tokens"] = [repr(token_strs[i]) for i in local_idx]

    path = out_path or _OUT
    try:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:
        print(f"[HKVD SEL] write failed ({path}): {e}")

    print(f"[HKVD SEL] {rid} run_q_off={run_q_off} n={n} k={k} agg={_AGG} "
          f"recompute_pct={100.0*recompute_pct:.1f}% "
          f"cum_pct={100.0*cum_pct:.1f}% "
          f"-> recompute local={local_idx[:10]}{'...' if len(local_idx)>10 else ''}")
    return rec


def read_cached_v(kv_pool, layer_id, cached_slots):
    """Legacy single-layer reader (safe only in true full-recompute mode)."""
    buf = _value_buffer(kv_pool, layer_id)
    if buf is None:
        print("[HKVD] could not find a value-buffer accessor on the kv pool")
        return None
    v = buf[cached_slots]
    if v.dim() == 3:
        v = v.reshape(v.shape[0], -1)
    return v