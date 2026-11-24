"""SGLANG_SPLICE_TIMING=1: wall-clock time spent in named scheduler / splice
sections, printed every SGLANG_SPLICE_TIMING_EVERY seconds (default 10) as one
[SPLICE-TIMING] line of "name=total_s/calls". Off by default; when off,
timed() is a no-op context manager.

    with timed("splice.walk_plan"):
        ...

GPU work is asynchronous: a section that only launches kernels is cheap here
even when the kernels are slow. Sections that wait on the GPU (result
processing, .tolist(), .item()) absorb that time instead.
"""
import collections
import contextlib
import os
import time

ENABLED = os.environ.get("SGLANG_SPLICE_TIMING", "0") == "1"
_EVERY = float(os.environ.get("SGLANG_SPLICE_TIMING_EVERY", "10"))
_acc = collections.defaultdict(lambda: [0.0, 0])
_last = [time.perf_counter()]


@contextlib.contextmanager
def _timed(name):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t1 = time.perf_counter()
        a = _acc[name]
        a[0] += t1 - t0
        a[1] += 1
        if t1 - _last[0] >= _EVERY:
            _last[0] = t1
            report()


@contextlib.contextmanager
def _noop(name):
    yield


timed = _timed if ENABLED else _noop


@contextlib.contextmanager
def _timed_sync(name):
    """timed(), with the GPU synchronized on both ends so the section's own
    kernels are counted (only while SGLANG_SPLICE_TIMING=1)."""
    import torch
    torch.cuda.synchronize()
    with _timed(name):
        yield
        torch.cuda.synchronize()


# SGLANG_SPLICE_TIMING_NOSYNC=1: timed_sync measures like timed() (no device
# syncs), so enabling timing does not itself stall the overlap scheduler
timed_sync = (_timed if os.environ.get("SGLANG_SPLICE_TIMING_NOSYNC") == "1" else _timed_sync) \
    if ENABLED else _noop


def add(name, dt):
    """Account dt seconds to name (for sections that are not one block)."""
    if ENABLED:
        a = _acc[name]
        a[0] += dt
        a[1] += 1


def report():
    items = sorted(_acc.items(), key=lambda kv: -kv[1][0])
    print("[SPLICE-TIMING] " + " ".join(f"{k}={v[0]:.3f}/{v[1]}" for k, v in items), flush=True)
