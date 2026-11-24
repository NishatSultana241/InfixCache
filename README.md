# InfixCache

**Content-addressed KV reuse for mid-prompt sharing in LLM serving.**

Prefix caching (vLLM APC, SGLang RadixAttention) reuses KV only when the shared text is a
*leading prefix*. In RAG and multi-turn workloads, requests share passages in the **middle** of
the prompt, behind different system text, questions and neighbouring passages. InfixCache turns
SGLang's radix tree into a **DAG**, so every request that contains a cached span can reach it,
store it once, and reuse it in place at any offset. It decides what to recompute from one signal,
**where the question sits**.

<table>
<tr>
<td width="50%" align="center"><img src="assets/radix_vs_dag.png" alt="Radix tree vs DAG" width="100%"><br><sub><b>Radix tree → DAG.</b> A radix tree stores a shared infix once per path; a content-addressed merge edge lets both paths reach one KV copy.</sub></td>
<td width="50%" align="center"><img src="assets/overview.png" alt="InfixCache overview" width="100%"><br><sub><b>Overview.</b> DAG lookup with a content index, question-position repair, in-place sharing with pre-RoPE keys, and path linking when a request finishes.</sub></td>
</tr>
</table>

## Headline results

Measured on NVIDIA A100 80 GB GPUs; see the paper and the [artifact](benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/README.md) for the setup.

| | Result |
|---|---|
| 🧠 **More reuse** | Up to **5.1×** more tokens served from cache per request than RadixAttention (4 tasks, 3 models) |
| ⚡ **Faster first token** | **1.7–2.7×** lower TTFT than RadixAttention and **1.6–2.6×** lower than vLLM APC across concurrency 8–64 |
| ⏱️ **Faster end to end** | **1.2–1.8×** and **1.1–1.8×** lower end-to-end latency than RadixAttention and vLLM APC |
| 🌐 **Live serving** | **1.6–5.5×** lower mean TTFT than RadixAttention at 16 req/s (Poisson arrivals) |
| 🎯 **Quality kept** | Matches full-recomputation quality on question-first requests across five models; fixed-budget, random or drift-score repair lose up to **0.23 F1** |
| 🛠️ **Cheap repair** | **3 ms** per request for the whole repair hot path, against **38–56 ms** for EPIC and its CacheBlend implementation |
| 🔁 **Follow-up turns** | Path linking makes a second turn a cached prefix: **6.4×** faster to first token than without linking (Llama-3-8B) |

## How it works

1. **DAG-extended radix tree.** A content index (block hash → node, offset) finds a cached span wherever it sits in the prompt. A merge edge connects the new path to that span, so the span's KV is stored once and reachable from every path that contains it.
2. **Question-position repair.** When the question comes *after* the reused passages, reused KV is nearly as good as a fresh prefill, so InfixCache keeps all of it. When the question comes *before* them, no partial recomputation recovers the lost quality, so InfixCache recomputes the spans. The position is sent by the client or detected from the cache; there is no scoring pass.
3. **Position-guided KV sharing.** Keys are stored before RoPE and rotated inside the attention kernel, so one copy of a span is valid at any offset and is read in place. Scaled-RoPE models (Llama-3.1, YaRN) use a copy that is re-rotated with the model's own frequencies.
4. **Path linking.** When a request that borrowed a span finishes, its path is linked through the shared span instead of copying it, so its next turn finds the whole first turn as a cached prefix.

InfixCache lives inside SGLang (`python/sglang/srt/mem_cache/`) and keeps the engine's batched
prefill, scheduling, memory management and eviction. It is turned on with environment variables
(`SGLANG_DAG_*`, `SGLANG_SPLICE_*`, `SGLANG_ROPE_*`); the artifact README lists every flag.

## Repository layout

| Path | Contents |
|---|---|
| `python/` | SGLang with InfixCache. Core files: `sglang/srt/mem_cache/cpp_radix_tree/tree_v2*` (the DAG tree, C++, compiled at first use), `radix_cache_cpp.py`, `dag_splice.py`, `divergence.py` |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/` | **Reproducing the paper:** `README.md`, `reproduce.sh`, `check_claims.py`, environment files |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/` | Workload drivers (`proper_concurrent_eval.py`, `benchmark_eval.py`) and, under `vldb_submission/`, the experiment scripts and their result logs |
| `benchmark/rag_divergence_pilot/vllm_with_lmcache/` | vLLM APC, LMCache CacheBlend and EPIC baseline drivers |
| `benchmark/agentic/` | Scaled-RoPE experiment |

## Quick start

Requirements: Linux, an NVIDIA A100 80 GB (two for every experiment), a driver for CUDA 13.0,
and Hugging Face access to the gated Llama models.

**Docker** (the reference layout under `/workspace`):

```bash
docker build -t infixcache .                     # --build-arg WITH_BASELINES=1 adds vLLM/LMCache
docker run --gpus all -it -v /path/to/hf_cache:/workspace/hf_cache infixcache
cd /workspace/InfixCache/benchmark/rag_divergence_pilot/DAG_SPLICE/artifact
bash reproduce.sh setup-data
bash reproduce.sh smoke                          # ~5 min on one GPU: InfixCache vs RadixAttention
```

**Conda:** see section 2 of the [artifact README](benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/README.md).

The paper's result logs are included (trimmed to the lines the analysis reads), so
`bash reproduce.sh check` reprints every headline number without a GPU.

## License

Apache License 2.0 (see `LICENSE`). InfixCache is built on [SGLang](https://github.com/sgl-project/sglang);
see `NOTICE`.
