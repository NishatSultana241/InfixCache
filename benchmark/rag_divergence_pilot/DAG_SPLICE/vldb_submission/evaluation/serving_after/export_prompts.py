#!/usr/bin/env python3
"""
Prompts for the live-serving rerun (adaptive_repair.md section 34): the
question-after stable evaluation's own prompts (../after_stable/prompts,
seeds 0-2 pooled, waves 1 and 2), decoded to text for sglang.bench_serving's
custom dataset ({"conversations": [user, assistant]} per line).

Writes prompts/<model>_<dataset>.jsonl and prompts/<model>_<dataset>.outlen
(the evaluation's max_new_tokens, passed as --sharegpt-output-len).

usage: python export_prompts.py        (sglang_orig env)
"""

import glob
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "after_stable" / "prompts"
MODELS = ["meta-llama/Meta-Llama-3-8B-Instruct", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-32B-Instruct"]
DATASETS = ["musique", "qmsum"]


def main():
    out_dir = HERE / "prompts"
    out_dir.mkdir(exist_ok=True)
    for model in MODELS:
        tok = AutoTokenizer.from_pretrained(model)
        name = model.split("/")[-1]
        for ds in DATASETS:
            rows, outlen = [], None
            for f in sorted(glob.glob(str(SRC / f"{name}_{ds}_s*.json"))):
                d = json.load(open(f))
                outlen = d["max_new_tokens"]
                for p in d["prompts"]:
                    ids = p["ids"]
                    if tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id:
                        ids = ids[1:]  # the server's tokenizer adds BOS itself
                    rows.append({"conversations": [
                        {"from": "human", "value": tok.decode(ids)},
                        {"from": "gpt", "value": p["golds"][0] if p["golds"] else "-"}]})
            path = out_dir / f"{name}_{ds}.jsonl"
            with open(path, "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            (out_dir / f"{name}_{ds}.outlen").write_text(str(outlen))
            print(f"{path.name}: {len(rows)} prompts, output len {outlen}")


if __name__ == "__main__":
    main()
