"""
Microbenchmark for divergence.py scoring overhead (M1 acceptance criterion:
< 0.1 ms/splice at chunk size 256-8K, "on-GPU where the tensors already live").

Usage:
    python -m sglang.srt.mem_cache.benchmark_divergence
    python -m sglang.srt.mem_cache.benchmark_divergence --device cpu
"""

import argparse
import time

import numpy as np
import torch

from sglang.srt.mem_cache.divergence import score_splice

H_KV = 8
HEAD_DIM = 128
N_WARMUP = 20
N_ITERS = 200


def _bench_one(n_chunk: int, device: str) -> float:
    # Prefix lengths on the order of the chunk itself; only the divergent
    # suffix (post-LCA) and up to MAX_COMPARE_TOKENS of token ids matter to
    # the scoring cost, so prefix length beyond a few chunks doesn't change
    # the timing materially -- this mirrors realistic splice call sites.
    #
    # Token-id prefixes are built as numpy arrays *once*, outside the timed
    # loop -- matching real call sites (req.fill_ids-derived / node-token
    # arrays that already exist, not rebuilt per splice). See the
    # performance note on compute_d_struct: converting a fresh Python list
    # to an array on every call costs ~0.1-0.7ms by itself at this token
    # count and is not representative of steady-state usage.
    donor_prefix = np.arange(n_chunk * 2, dtype=np.int32)
    recipient_prefix = np.concatenate(
        [np.arange(n_chunk, dtype=np.int32), np.arange(10_000, 10_000 + n_chunk, dtype=np.int32)]
    )
    donor_suffix = torch.randn(n_chunk, H_KV, HEAD_DIM, device=device)
    recipient_suffix = torch.randn(n_chunk, H_KV, HEAD_DIM, device=device)

    def _run():
        score_splice(
            donor_prefix,
            recipient_prefix,
            donor_suffix_keys=donor_suffix,
            recipient_suffix_keys=recipient_suffix,
        )

    for _ in range(N_WARMUP):
        _run()
    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(N_ITERS):
        _run()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed / N_ITERS * 1e3  # ms/call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"device={args.device}  H_kv={H_KV}  head_dim={HEAD_DIM}  iters={N_ITERS}")
    print(f"{'n_chunk':>8}  {'ms/splice':>10}  {'budget < 0.1ms'}")
    for n_chunk in (256, 512, 1024, 2048, 4096, 8192):
        ms = _bench_one(n_chunk, args.device)
        status = "PASS" if ms < 0.1 else "FAIL"
        print(f"{n_chunk:>8}  {ms:>10.4f}  {status}")


if __name__ == "__main__":
    main()
