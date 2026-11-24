# InfixCache

InfixCache reuses the KV cache of content that is shared across LLM requests **anywhere in the
prompt**, not only in a leading prefix. It extends SGLang's radix tree into a directed acyclic
graph (DAG) with content-addressed merge edges. Each shared span is stored once, reused in place at
any prompt offset, and repaired according to where the request's question sits.

This repository holds the implementation and the artifact for the VLDB paper *InfixCache:
Content-Addressed KV Reuse for Mid-Prompt Sharing in LLM Serving*.

| Path | Contents |
|---|---|
| `python/` | SGLang with InfixCache (installed with `pip install -e python/`). The main files are `sglang/srt/mem_cache/cpp_radix_tree/tree_v2*` (the DAG tree, C++, compiled at first use), `radix_cache_cpp.py`, `dag_splice.py` and `divergence.py`. |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/` | **Start here to reproduce the paper:** `README.md`, `reproduce.sh`, `check_claims.py`, environment files |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/` | Workload drivers (`proper_concurrent_eval.py`, `benchmark_eval.py`) and, under `vldb_submission/`, the experiment scripts and their result logs |
| `benchmark/rag_divergence_pilot/vllm_with_lmcache/` | Drivers for the vLLM APC, LMCache CacheBlend and EPIC baselines |
| `benchmark/agentic/` | Scaled-RoPE experiment (Figure 11) |

InfixCache is enabled through environment variables (`SGLANG_DAG_*`, `SGLANG_SPLICE_*`,
`SGLANG_ROPE_*`); the artifact README lists each one with its default and the value the paper used.

## Quick start

Requirements: Linux, an NVIDIA A100 80 GB (two for the full set of experiments), a driver for
CUDA 13.0, and Hugging Face access to the gated Llama models.

**Docker** (the reference layout under `/workspace`):

```bash
docker build -t infixcache .                         # add --build-arg WITH_BASELINES=1 for vLLM/LMCache
docker run --gpus all -it -v /path/to/hf_cache:/workspace/hf_cache infixcache
cd /workspace/InfixCache/benchmark/rag_divergence_pilot/DAG_SPLICE/artifact
bash reproduce.sh setup-data && bash reproduce.sh smoke
```

**Conda**: see section 2 of the
[artifact README](benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/README.md).

The result logs of the paper's runs are included (trimmed to the lines the analysis reads), so
`bash reproduce.sh check` reprints every claim's numbers without a GPU.

## License

Apache License 2.0 (see `LICENSE`). InfixCache is built on [SGLang](https://github.com/sgl-project/sglang);
see `NOTICE`.
