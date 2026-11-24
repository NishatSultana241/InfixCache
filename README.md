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
| `requirements.txt` | Pinned dependencies plus this repository's `python/` (editable install) |
| `infixcache.env` | The settings that switch InfixCache on (the paper's configuration) |
| `python/` | SGLang with InfixCache. Core files: `sglang/srt/mem_cache/cpp_radix_tree/tree_v2*` (the DAG tree, C++, compiled at first use), `radix_cache_cpp.py`, `dag_splice.py`, `divergence.py` |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/` | **Reproducing the paper:** `README.md`, `reproduce.sh`, `check_claims.py`, environment files |
| `benchmark/rag_divergence_pilot/DAG_SPLICE/` | Workload drivers (`proper_concurrent_eval.py`, `benchmark_eval.py`) and, under `vldb_submission/`, the experiment scripts and their result logs |
| `benchmark/rag_divergence_pilot/vllm_with_lmcache/` | vLLM APC, LMCache CacheBlend and EPIC baseline drivers |
| `benchmark/agentic/` | Scaled-RoPE experiment |

## Install and use InfixCache

You must install InfixCache before using it: it is a modified SGLang, so it replaces any
`sglang` already in the environment. Use a fresh environment.

**Requirements:** Linux, an NVIDIA GPU (tested on A100 80 GB), a driver for CUDA 13.0, the CUDA 13.0
toolkit (`nvcc`, for FlashInfer's kernel compilation), Python 3.14, a Rust toolchain and `protoc`.

```bash
git clone https://github.com/NishatSultana241/InfixCache.git && cd InfixCache

# build tools: Rust (for a small PyO3 extension) and protoc
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.90 && source $HOME/.cargo/env
conda create -y -n infixcache -c conda-forge python=3.14 libprotobuf && conda activate infixcache

# InfixCache and its pinned dependencies
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1     # PyO3 does not yet list Python 3.14
pip install -r requirements.txt
```

Check the install without a GPU. This also compiles the C++ DAG tree, which takes about a minute
the first time:

```bash
CUDA_VISIBLE_DEVICES= python -c "from sglang.srt.mem_cache.cpp_radix_tree.radix_tree import radix_tree_cpp; print('InfixCache OK')"
```

**Serve a model with InfixCache.** InfixCache is switched on by the settings in `infixcache.env`,
which are the exact settings of the paper's runs. Without them the server behaves like stock SGLang.

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
set -a; source infixcache.env; set +a
python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3-8B-Instruct --port 30000
```

Then send requests as to any SGLang server. Shared passages are found automatically, wherever
they sit in the prompt.

**Send the question's position to get the speedup.** InfixCache keeps reused passages that come
*before* the question and recomputes those after it. Tell it where the question ends with
`custom_params.question_end`, the token offset right after the question. In the usual layout,
where the question is last, pass the prompt's length in tokens:

```json
{"text": "...", "sampling_params": {"max_new_tokens": 64, "custom_params": {"question_end": 412}}}
```

Without `question_end` the engine guesses the position from the cache. When new text (for example
an uncached passage) comes before a reused passage, it guesses "question first" and recomputes the
passage. The answer is still correct, but nothing is saved. In our server test, the same 172-token
passage was kept in full with `question_end` and recomputed in full without it.

The same install also works with a Docker image (the `Dockerfile` in this repository).

## Reproduce the paper (artifact)

Reproducing the paper's results is separate from using InfixCache. It needs extra environments
for the baselines (vLLM APC, LMCache CacheBlend, EPIC), the models and datasets, and two A100 80 GB
GPUs. Everything is in
**[`benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/`](benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/README.md)**:
its README maps each paper claim to a command, a runtime and an output file. In short:

```bash
cd benchmark/rag_divergence_pilot/DAG_SPLICE/artifact
bash reproduce.sh check          # no GPU: reprints every headline number from the included result logs
bash reproduce.sh setup-data     # models and datasets
bash reproduce.sh smoke          # ~5 min on one GPU: InfixCache vs RadixAttention
bash reproduce.sh eval           # one subcommand per claim: eval, ablation, repair-cost, serving, followup, rope
```

The paper's result logs are included, trimmed to the lines the analysis reads.

## License

Apache License 2.0 (see `LICENSE`). InfixCache is built on [SGLang](https://github.com/sgl-project/sglang);
see `NOTICE`.
