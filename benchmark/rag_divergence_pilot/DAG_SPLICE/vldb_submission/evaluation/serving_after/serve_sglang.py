#!/usr/bin/env python3
"""
Launch sglang.launch_server with exactly the evaluation's engine flags for an
arm: importing benchmark_eval with that arm sets them (as proper_concurrent_eval
does in-process), plus SGLANG_DAG_INPLACE_SHARE=1 for best (run_eval.sh).

usage: python serve_sglang.py <best|e> <model> <port> [splice dump path]
"""

import os
import sys
from pathlib import Path

arm, model, port = sys.argv[1], sys.argv[2], sys.argv[3]
dump = sys.argv[4] if len(sys.argv) > 4 else None
os.environ["SGLANG_EVAL_MODEL"] = model
if arm == "best":
    os.environ.setdefault("SGLANG_DAG_INPLACE_SHARE", "1")
sys.argv = [sys.argv[0], arm, "8", "musique"]           # benchmark_eval parses argv on import
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # DAG_SPLICE
import benchmark_eval  # noqa: E402,F401  (sets the arm's environment)

if dump:
    os.environ["SGLANG_SPLICE_DUMP_JSONL"] = dump
args = [sys.executable, "-m", "sglang.launch_server", "--model-path", model,
        "--port", port, "--mem-fraction-static", os.environ.get("SGLANG_EVAL_MEM_FRACTION", "0.9")]
# SGLANG_SERVE_EXTRA: extra launch_server flags, e.g. "--schedule-conservativeness 1.5"
args += os.environ.get("SGLANG_SERVE_EXTRA", "").split()
os.execv(sys.executable, args)
