# InfixCache: reproducibility artifact

This folder reproduces the claims in the abstract of *InfixCache: Content-Addressed KV Reuse for
Mid-Prompt Sharing in LLM Serving*, plus two body results the abstract depends on (the two-turn
workload and the scaled-RoPE comparison).

InfixCache is implemented inside SGLang in this repository (`python/sglang/srt/`, mainly
`mem_cache/cpp_radix_tree/tree_v2*.{cpp,h}`, `mem_cache/radix_cache_cpp.py`,
`mem_cache/dag_splice.py` and `mem_cache/divergence.py`). It is controlled entirely through
`SGLANG_DAG_*`, `SGLANG_SPLICE_*` and `SGLANG_ROPE_*` environment variables (listed in [§6](#6-environment-flags)).
No engine code is specific to this artifact. Every experiment runs a queue script from
`vldb_submission/` or `benchmark/agentic/`, which is the same script that produced the paper's
numbers.

| File | Purpose |
|---|---|
| `reproduce.sh` | One subcommand per claim, plus `setup-data`, `smoke`, `check` and `all` |
| `check_claims.py` | Recomputes every claim's numbers from the result files (CPU only) |
| `envs/*.environment.yml`, `envs/*.requirements.txt` | Exported from the four conda environments used for the paper |

---

## 1. Hardware and software requirements

| | Needed |
|---|---|
| GPUs | 2 × NVIDIA A100 80 GB (every model runs on one GPU; `ablation`, `repair-cost` and `followup` address GPU index 1 directly, so they need two). `smoke`, `serving` and `eval` run on one GPU. |
| Disk | About 200 GB for model weights in bf16 (Qwen2.5-32B ≈ 65 GB, Qwen2.5-14B ≈ 30 GB, five 7–8B models ≈ 15–16 GB each), plus about 1 GB of datasets. This is an estimate from parameter counts, not a measurement. |
| OS | Linux x86-64 (the paper used Ubuntu, kernel 5.15) |
| CUDA toolkits | **CUDA 13.0** (`nvcc`), used by SGLang, vLLM and LMCache, because FlashInfer JIT-compiles kernels at first use. **CUDA 12.3** only to *build* EPIC's vLLM fork (the paper's build is `vllm 0.1.dev4+g3204410f1.cu123`). EPIC runs on its torch 2.5.1+cu121 wheels; the scripts put `/usr/local/cuda-12.5/bin` on its PATH, which did not exist on the paper machine either. |
| Driver | One that supports CUDA 13.0 |
| Conda | Miniconda or Anaconda |
| Hugging Face | An account with access to the gated `meta-llama/*` models (`hf auth login`) |

## 2. Installation

```bash
git clone https://github.com/NishatSultana241/InfixCache.git && cd InfixCache
# or build the Docker image instead of steps 1-2: see the repository README

# 0) Build tools: a Rust toolchain (python/ builds a small PyO3 extension from rust/sglang-grpc;
#    rust-toolchain.toml pins 1.90). protoc comes from the env files (conda-forge libprotobuf).
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.90
source $HOME/.cargo/env
# PyO3 (used by outlines-core and the extension) does not yet list Python 3.14; this lets it build
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

# 1) InfixCache / SGLang (all SGLang arms: InfixCache, RadixAttention, full recompute)
conda env create -f benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/envs/sglang_orig.environment.yml
conda activate sglang_orig
pip install --no-deps -e python/       # editable install of this checkout; deps are pinned by the env file
export PATH=/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0

# 2) InfixCache for the scaled-RoPE experiment (rope); same checkout, Python 3.12
conda env create -f benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/envs/sglang_infixcache.environment.yml
conda run -n sglang_infixcache pip install --no-deps -e python/
#    this env needs USE_HUB_KERNELS=0 (reproduce.sh exports it)

# 3) Baselines: vLLM 0.25.1 APC and LMCache 0.5.3 CacheBlend
conda env create -f benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/envs/lmcache_test.environment.yml

# 4) Baseline: EPIC (LegoLink, EPIC's CacheBlend). The pip section installs EPIC's vLLM fork
#    from github.com/DerekHJH/epic at commit 3204410f, which compiles against CUDA 12.3.
CUDA_HOME=/usr/local/cuda-12.3 PATH=/usr/local/cuda-12.3/bin:$PATH \
  conda env create -f benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/envs/epic.environment.yml
```

If `conda env create` fails on a pip pin, create the environment with the Python version in the
`.yml` and run `pip install -r envs/<env>.requirements.txt` instead. The `-e ./python` line in
`sglang_*.requirements.txt` must be run from the repository root. `sglang` itself is not pinned in
these files because it is this checkout, installed with `pip install -e python/`. Without git tags
it reports version `0.0.0.dev0`; that is expected.

**Install check (CPU only).** This imports InfixCache and JIT-compiles the C++ DAG tree, which
takes about a minute the first time. Steps 0–1 were tested this way in a fresh environment built from
`envs/sglang_orig.environment.yml` on 2026-11-24:

```bash
CUDA_VISIBLE_DEVICES= python -c "from sglang.srt.mem_cache.cpp_radix_tree.radix_tree import radix_tree_cpp; \
import sglang.srt.mem_cache.dag_splice; print('InfixCache OK')"
```

Key versions (from the exports): `sglang_orig`: Python 3.14.6, torch 2.11.0, flashinfer 0.6.11.post1,
sglang-kernel 0.4.2.post2, transformers 5.6.0. `lmcache_test`: vllm 0.25.1, lmcache 0.5.3.
`epic`: torch 2.5.1+cu121, transformers 4.48.2.

### Paths

The queue scripts hard-code one reference layout: the `PAPER_*` values at the top of
`reproduce.sh` (envs in `/workspace/envs/<env>`, cache `/workspace/hf_cache`, models
`/workspace/models`, repository `/workspace/InfixCache`). The Docker image in the repository root
uses exactly this layout, so inside it nothing needs setting. Elsewhere, tell `reproduce.sh` where
things are:

```bash
export CONDA_ENVS=$HOME/miniconda3/envs   # folder holding the four envs above
export HF_HOME=/data/hf_cache             # model + dataset cache
export MODELS_DIR=/data/models            # rope builds Qwen2.5-7B-Instruct-yarn4 here
export CUDA13=/usr/local/cuda-13.0
```

When any of these differ from the reference layout, `reproduce.sh` runs each queue script from a
copy with only those path prefixes substituted (`.<script>.artifact.sh`, written next to the
original, so its relative paths still resolve). The original scripts are never edited. The
repository path is detected automatically.

## 3. Models and datasets

```bash
cd benchmark/rag_divergence_pilot/DAG_SPLICE/artifact
bash reproduce.sh setup-data
```

This downloads the following into `$HF_HOME`:

| Kind | Items |
|---|---|
| Models | `meta-llama/Meta-Llama-3-8B-Instruct`, `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-32B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` |
| HF datasets | `dgslibisey/MuSiQue`, `SetFit/TREC-QC`, `wmt/wmt16` (de-en), `hotpotqa/hotpot_qa`, `voidful/2WikiMultihopQA` |
| LongBench | `THUDM/LongBench` `data.zip`, unpacked to `DAG_SPLICE/data/longbench/data/`. QMSum and LongBench 2WikiMultihopQA are read from there. |

It also copies Mistral's `tokenizer.model.v3` to `tokenizer.model` (EPIC needs it). The `rope`
queue then builds `Qwen2.5-7B-Instruct-yarn4` (YaRN, factor 4, original 32,768 positions) from the
Qwen2.5-7B snapshot. The experiments run with `HF_HUB_OFFLINE=1`.

The exact token-id prompts of every paper run are in git and are reused when present:
`vldb_submission/evaluation/after_stable/prompts/` and `vldb_submission/experiment5/vllm_cmp/prompts_musique_{llama3,mistral}.json`.
The serving prompts are regenerated from the former by `serving_after/export_prompts.py`.

## 4. Running

```bash
cd benchmark/rag_divergence_pilot/DAG_SPLICE/artifact
mkdir -p logs
bash reproduce.sh smoke                                      # first: ~10 min, one GPU
setsid nohup bash reproduce.sh eval > logs/eval.nohup 2>&1 < /dev/null &
bash reproduce.sh check                                      # any time; CPU only
```

* Every subcommand is safe under `nohup`/`setsid`: nothing reads the terminal, and all output goes to
  `logs/<subcommand>.out` and to the queue's own `.out` file.
* **Finished runs are skipped.** Each queue script skips a cell whose log already holds a
  `PILOT_RESULT` line (or, for serving, whose output file exists). A crashed or killed subcommand can
  therefore be relaunched with the same command. A subcommand that finished writes
  `logs/<subcommand>.done` and is skipped on the next call; use `FORCE=1` to re-enter it, which
  still skips finished cells. To redo a cell, delete its log.
* `logs/<subcommand>.lock` stops two copies of one subcommand. The queues also wait until a GPU
  has less than 2 GB in use before each cell starts, so they do not collide with other jobs.
* Results go where the paper's results are (`vldb_submission/...`, `benchmark/agentic/results/...`).
  The result logs are gitignored, so on a fresh clone every cell runs.
* `bash reproduce.sh all` runs eval → ablation → repair-cost → serving → followup → rope → check.

**Smoke test.** This runs InfixCache (`best`) and RadixAttention (`base`) on Llama-3-8B, MuSiQue,
question after the passages, 32 requests in groups of four, eight concurrent, on `$GPU` (default 0).
It prints a table and `SMOKE_OK`. InfixCache should show splice events and a lower TTFT than
`base`. The *cached tokens* column is the engine's own count, which leaves out spliced infix
tokens. `check_claims.py` counts those from the splice dump. The first engine start JIT-compiles
FlashInfer kernels and can take several minutes; a rerun is faster.

Reference run (2026-11-24, one A100 80 GB PCIe, fresh env built from `envs/`, FlashInfer JIT cache
already warm): 4 min 8 s in total.

| arm | TTFT s | E2E s | F1 | cached tokens/req (engine) | splice events |
|---|---|---|---|---|---|
| base | 0.240 | 0.626 | 0.401 | 150 | 0 |
| best | 0.125 | 0.371 | 0.421 | 199 | 66 |

Expect InfixCache's TTFT to be roughly half of RadixAttention's, with similar F1 and a nonzero
splice-event count. Exact values vary with the GPU and between runs.

## 5. Claims → experiments

Paper values are quoted from the abstract (body section in brackets). *Recomputed* is what
`check_claims.py` prints from the result files of the paper runs (as of 2026-11-24). Runtimes are
measured from the timestamps in each queue's own log (sum of per-cell times; wall time in brackets).

| # | Claim (paper) | Recomputed from result files | Subcommand → script | Output | Runtime | Status |
|---|---|---|---|---|---|---|
| C1 | Reused KV is nearly as good as fresh prefill when the question follows the reused content; when it precedes, partial recomputation cannot recover quality (§7.1, §7.3) | MuSiQue, no repair, question after: 85–95% of full-recompute F1 per model; question first: see C2 | `ablation` → `vldb_submission/Ablation2_questionPosition/run_ablation.sh` | `Ablation2_questionPosition/summary.md` | 17.6 GPU-h (9.2 h on 2 GPUs) | TRACED. The "partial recomputation" half also rests on Tables 4–5 (Qwen2.5-32B token and layer sweeps), whose scripts are **UNTRACED** (not located). |
| C2 | Position rule matches full recomputation on question-first requests across five models; fixed budget, random selection or drift scores lose up to 0.23 F1 (Table 2) | Position (client) vs full, question-first, all 5 models: within 0.006 F1. Largest loss vs full: fixed 0.089, random 0.218, drift 0.229. Overall-metric wins over 20 model–task pairs at the tables' 3 decimals: fixed 15 (+1 tie), drift 16, random 16, reversed 18 | `ablation` (same run) | same | same run | TRACED. 0.23 is the loss vs full recomputation; §7.1's 0.24 is the loss vs the position rule (0.577 − 0.342 on Qwen2.5-32B). |
| C3 | Across four tasks and three models, InfixCache caches up to 5.1× more tokens per request than RadixAttention (§6.2, Fig. 5) | Over Llama-3-8B, Qwen3-8B and Qwen2.5-32B and C = 8–64: MuSiQue 4.78–5.14× (621–742 tokens/req), QMSum 2.63–3.55×, WMT16 3.40–4.27×, TREC 1.19–1.24× | `eval` → `vldb_submission/evaluation/after_stable/run_eval_after.sh`; figures `evaluation/plot_eval_grid.py after_stable` | `evaluation/after_stable/<model>/<ds>/s<seed>/c<C>/<arm>.log`, `after_stable/plots/eval_cached_tokens_*.pdf` | 22.3 GPU-h (22.8 h on 1 GPU) | TRACED. 5 of 192 Qwen2.5-32B cells have no result (`summarize.py` crashes on them; the plots skip them). |
| C4 | Across concurrency 8–64, TTFT 1.7–2.7× lower than RadixAttention and 1.6–2.6× lower than vLLM APC; E2E 1.2–1.8× and 1.1–1.8× (§6.3, Figs. 6–7) | MuSiQue, QMSum, WMT16, 3 models, C = 8–64: TTFT 1.68–2.73× and 1.62–2.59×; E2E 1.18–1.82× and 1.14–1.81×. These exclude Qwen2.5-32B QMSum at C=64 (KV pool full; TTFT 1.22× and 1.14×), which §6.3 discusses | `eval` (same run) | `after_stable/plots/eval_{ttft,e2e}_*.pdf` | same run | TRACED |
| C5 | Against EPIC and its CacheBlend: full-recomputation F1 within run-to-run variation, and repair overhead 3 ms instead of 38–56 ms per request (§6.3) | InfixCache hot path 2.72 ms (Llama-3-8B), 3.37 ms (Mistral-7B). EPIC mechanism at its paper settings (LegoLink-2, LegoLink-16, CacheBlend-15): 38.49–55.97 ms | `repair-cost` → `evaluation/repair_timing/run.sh`, then `run2.sh` | `evaluation/repair_timing/summary.md` | ≈20 min (12 cells, one seed) | Overhead TRACED (mechanism cost only; InfixCache recomputes ≈53% of reused tokens vs EPIC's 15%). The F1 half is supported by C2 (position vs full, 3 seeds) and C8 (vs EPIC/CacheBlend), not by this run. |
| C6 | Under live serving at 16 req/s, mean TTFT 1.6–5.5× lower than RadixAttention (§6.4, Fig. 8) | 16 req/s: Llama-3-8B MuSiQue 4.72×, QMSum 1.57×; Qwen3-8B MuSiQue 5.46×, QMSum 1.63×. Not in the paper: Qwen2.5-32B MuSiQue 1.25× | `serving` → `evaluation/serving_after/run_serving.sh` (+ `export_prompts.py`, `plot_serving.py`) | `serving_after/<model>/<arm>_<ds>_r<rate>.jsonl`, `serving_ttft.pdf`, `serving_table.tex` | 3.1 GPU-h (3.5 h on 1 GPU) | TRACED. `run_serving.sh` also runs Qwen2.5-32B; the paper leaves it out because its QMSum InfixCache runs ran out of KV. |
| C7 | (§7.2, Table 3) Path linking makes a request's second turn a cached prefix: 6.4× faster second-turn TTFT than without linking on Llama-3-8B, and 2.6–6.9× faster than a content-hash index | Second-turn TTFT, InfixCache / w/o linking / content hash: Llama-3-8B 0.11/0.70/0.60 s, Qwen2.5-14B 0.17/1.41/1.18 s, Mistral-7B 0.13/0.46/0.34 s | `followup` → `evaluation/overhead_seeds/run.sh` (Llama), `evaluation/q6_models/run.sh` (Qwen-14B, Mistral), `evaluation/chash_link/run.sh` (ARM=chash_link, chash_own) | `evaluation/chash_link/summary.md` | ≈1.5 h on 2 GPUs | TRACED. Needs `SGLANG_SPLICE_CHAIN_TRIE=1` and `SGLANG_DAG_HANG_BORROWED=1` (both on by default for arm best). |
| C8 | (§6.6, Fig. 11) With scaled RoPE (Llama-3.1-8B, Qwen2.5-7B YaRN×4), InfixCache stays within noise of full recompute; position-independent baselines lose 0.18–0.23 F1 | F1 InfixCache / full: 0.451/0.458 and 0.402/0.424; EPIC LegoLink 0.282, CacheBlend 0.262 and 0.194 | `rope` → `benchmark/agentic/rope_check/run_q5_baselines.sh` (calls `run_e2e.sh`) | `benchmark/agentic/results/rope/e2e/q5_table.md`, `q5_scaled_rope_all.pdf` | ≈25 min on 2 GPUs (one seed) | TRACED |

Not covered: Table 1 (§6.6, dynamic NTK, InternLM2.5), Figure 12 (§6.7, CrewAI/LangGraph), and the
Mixtral/Yi discussion (§8). These are not abstract claims. Their queues are
`benchmark/agentic/rope_check/run_ntk_*.sh`, `benchmark/agentic/multiagent/run_regen_all.sh` and
`vldb_submission/evaluation/model_gaps/run_model_gaps.sh`.

## 6. Environment flags

**How the paper sets them.** The InfixCache configuration in every paper run is
`benchmark_eval.py` arm **`best`** (`benchmark_eval.py:94-149` and `:211-296`). It sets the flags
with `os.environ.setdefault`, so a value exported beforehand wins. The queue scripts add
`SGLANG_DAG_INPLACE_SHARE=1`, except the scaled-RoPE run, which uses the copy path (`=0`). The
RadixAttention baseline (arm `e`/`base`) turns off the C++ DAG tree
(`SGLANG_EXPERIMENTAL_CPP_RADIX_TREE=0`) and splicing. Full recompute (arm `a`/`full`) disables
splicing.

Column *Paper*: **ON = value** means set in every InfixCache run; **default** means not set, so
the default applied; **exp: …** means set only in the named experiment; **off** means not used by
any paper result.

> **`SGLANG_DAG_SPLIT_FIX`.** `benchmark_eval.py:236-239` sets it to 1 for arm `best`, so every
> InfixCache result in the paper ran with it on, and those runs finished. The hang recorded for this
> flag was on older arm-d/arm-c runs (multinews), not on arm `best`. Exporting
> `SGLANG_DAG_SPLIT_FIX=0` turns it off, but that changes the tree's insert path, so the results
> will not match the paper's.

### 6.1 DAG tree (`SGLANG_DAG_*`)

| Flag | Default | What it does | Paper |
|---|---|---|---|
| `SGLANG_DAG_SPLICE` | 0 | Master switch for splicing reused infix spans into a request (scheduler Phase B) | ON = 1 |
| `SGLANG_DAG_INPLACE_SHARE` | 0 | Store K without RoPE and rotate it in FlashInfer by each reader's position, so a donor's KV is shared in place at any offset. Turned off automatically for RoPE types the kernel cannot express (llama3, YaRN) | ON = 1; exp: rope uses 0 (copy path) |
| `SGLANG_DAG_INPLACE_SHARE_STRICT` | 0 | Error out instead of falling back when in-place sharing is unsupported | off |
| `SGLANG_DAG_INPLACE_MIN_LEN` | 16 | Shortest shifted hop that is shared in place | default |
| `SGLANG_DAG_SAFE_INSERT` | 0 | Never store one KV slot in two tree nodes | ON = 1 |
| `SGLANG_DAG_SPLIT_FIX` | 0 | Insert-path fix: offset-0-only run splitting and whole-node merges (no ~1,400-node fragmentation) | ON = 1 (see note above) |
| `SGLANG_DAG_SPLIT_REINDEX` | 0 | Keep content-index offsets correct across `split_node` | ON = 1 |
| `SGLANG_DAG_HOP_AFTER_SPLIT` | 0 | Try a DAG hop right after a partial trie match splits a node | ON = 1 |
| `SGLANG_DAG_SAME_POS_HOPS` | 0 | Share a donor only at the same position (overridden by in-place sharing) | ON = 1 (inactive under in-place sharing) |
| `SGLANG_DAG_HANG_BORROWED` | 0 | **Path linking**: a finished request links its tree path through the spans it borrowed, so its next turn is a cached prefix | ON = 1; exp: followup "w/o path linking" and content-hash arms use 0 |
| `SGLANG_DAG_GRAM_INDEX` | 0 | 16-token window index the engine uses to detect where the question sits | ON = 1 |
| `SGLANG_DAG_VERSIONS` | 0 | Keep several cached versions of a document and pick the closest context | off (= 0) |
| `SGLANG_DAG_VERSIONS_MAX` | 4 | Versions kept per document | off |
| `SGLANG_DAG_VERSION_MAX_DCTX` | 0.30 | Context distance above which a new version is computed | off |
| `SGLANG_DAG_VERSION_BACKGROUND` | 1 | Build better versions in the background when idle | off |
| `SGLANG_DAG_VERSION_BUILD_CHUNK` | 256 | Tokens per background version-build request | off |
| `SGLANG_DAG_VERSION_BUILD_QUEUE` | 16 | Max queued version builds | off |
| `SGLANG_DAG_VERSION_IDLE_MS` | 200 | GPU idle time before a version build starts | off |
| `SGLANG_DAG_MULTI_COPY` | 0 | Index every cached copy of a block and pick the longest match | off |
| `SGLANG_DAG_CONTEXT_PICK` | 0 | With MULTI_COPY, pick the copy with the most similar preceding context | off |
| `SGLANG_DAG_CONTEXT_WINDOW` | 256 | Tokens of context compared by CONTEXT_PICK | off |
| `SGLANG_DAG_EDGE_WALK` | 0 | Phase B match continues across node boundaries | off |
| `SGLANG_DAG_MIN_INDEX_LEN` | 0 | Skip content-index registration for documents shorter than this | default |
| `SGLANG_DAG_TAG_DEBUG` | 0 | Debug: tag nodes with their creator | off |
| `SGLANG_DAG_WALK_DEBUG` | 0 | Debug: print where `tree_walk_dag` stops | off |

### 6.2 Splicing and repair (`SGLANG_SPLICE_*`)

| Flag | Default | What it does | Paper |
|---|---|---|---|
| `SGLANG_SPLICE_FOLD_ENABLE` | unset | Fold reused spans into the request's prefill | ON = 1 |
| `SGLANG_SPLICE_GAP_FOLD_ENABLE` | unset | Reuse spans as gaps inside one prefill round | ON = 1 |
| `SGLANG_SPLICE_GAP_INPLACE` | 0 | KEEP runs between recomputed blocks borrow the donor's slots instead of copying | ON = 1 |
| `SGLANG_SPLICE_MIN_REUSE` | 128 | Shortest span worth splicing (tokens) | ON = 16 |
| `SGLANG_SPLICE_VALIDATE` | 1 | Validation checks in the scheduler | ON = 0 |
| `SGLANG_SPLICE_FOLD_ACCOUNTING_FIX` | 0 | KV-ownership fix: reset fold length after adoption | ON = 1 |
| `SGLANG_SPLICE_NO_REUSE_CAP` | 0 | Don't cut a prefill at each reuse span; take all spans in one round | ON = 1 |
| `SGLANG_SPLICE_MAX_GAPS_PER_ROUND` | 1 | Gap spans taken per scheduling round | ON = 64 |
| `SGLANG_SPLICE_MAX_KEEP_ISLANDS` | 8 | Max reused islands per spliced span | default |
| `SGLANG_SPLICE_HEADROOM` | 1.5 | KV headroom factor required before splicing | default |
| `SGLANG_SPLICE_QPOS` | 0 | **Question-position repair**: budget per request from where the question sits | ON = 1 |
| `SGLANG_SPLICE_QPOS_{RMIN,RMAX}_{FIRST,AFTER}` | unset | Budgets for question-first / question-after requests | ON: FIRST = 1.0/1.0, RMAX_AFTER = 0; exp: ablation "reversed" swaps them |
| `SGLANG_SPLICE_QPOS_MAX_Q` | 48 | Engine-side detection: max question length (tokens) | default (used by "Position (engine)") |
| `SGLANG_SPLICE_QPOS_MAX_TAIL` | 18 | Engine-side detection: max tail after the question | default |
| `SGLANG_SPLICE_RMIN` / `SGLANG_SPLICE_RMAX` | 0.0 / 0.30 | Global recompute-budget bounds; setting RMAX from outside turns QPOS off | ON: 0.0 / 0.30, superseded by the per-request QPOS budgets; exp: ablation "no repair" (0/0) and "fixed" (r/r) |
| `SGLANG_SPLICE_DIVERGENCE_ENABLE` | 0 | Enable score-driven recompute | ON = 1 |
| `SGLANG_SPLICE_CTX_JACCARD` | 0 | Score = 1 − Jaccard(donor context, request prefix) | ON = 1 |
| `SGLANG_SPLICE_REPAIR_EVERY_SPLICE` | 0 | Every scored span gets some repair | ON = 1 |
| `SGLANG_SPLICE_REPAIR_CHAIN` | 0 | Repair every segment of a chained match | ON = 1 |
| `SGLANG_SPLICE_CHAIN_TRIE` | 0 | Keep trie stretches after a DAG hop in the chain plan (needed for the follow-up-turn result) | ON = 1; exp: followup "w/o path linking" uses 0 |
| `SGLANG_SPLICE_FRONT_REPAIR` | 0 | Recompute a span's opening band | ON = 1 |
| `SGLANG_SPLICE_INTERIOR_REPAIR` | 0 | Recompute chosen blocks anywhere in a span | ON = 1 |
| `SGLANG_SPLICE_QUESTION_BLOCKS` | 0 | Choose repair blocks by question-token overlap | ON = 1 |
| `SGLANG_SPLICE_EXACT_BUDGET` | 0 | Recompute exactly the budget's tokens (not whole blocks) | ON = 1 |
| `SGLANG_SPLICE_REPAIR_BLOCK` | 64 | Repair block size (tokens) | ON = 64 |
| `SGLANG_SPLICE_FRONT_FLOOR_MODE` | always | When the first block is always recomputed | ON = fallback |
| `SGLANG_SPLICE_FRONT_FLOOR_BLOCKS` | 1 | Blocks in the front floor | default |
| `SGLANG_SPLICE_FRONT_FLOOR_TOKENS` | 16 | Tokens in the front floor (EXACT_BUDGET) | default |
| `SGLANG_SPLICE_QUESTION_TAIL` | 96 | Prompt-tail tokens treated as the question | default |
| `SGLANG_SPLICE_PROFILE_SELECT` | 0 | Place repair by stored drift profiles | ON = 0 |
| `SGLANG_SPLICE_DSTRUCT_MODE` | boundary | Where structural divergence is measured | ON = chunk |
| `SGLANG_SPLICE_WSTRUCT` | 0.5 | Weight of structural divergence | ON = 0.5 |
| `SGLANG_SPLICE_GAMMA` | 1.0 | Budget curve exponent | default |
| `SGLANG_SPLICE_SELECTOR` | boundary | Token selector for score-based trims | default |
| `SGLANG_SPLICE_REPAIR_POLICY` | qpos | `qpos` or `provenance` (same-task spans kept) | default |
| `SGLANG_SPLICE_MAX_COMPARE_TOKENS` | 8192 | Divergence comparison cap | default |
| `SGLANG_SPLICE_MAX_REPR_TOKENS` | 2048 | Representation-divergence sample cap | default |
| `SGLANG_SPLICE_PROBE_LAYER` | per model | Layer for representation probes | default |
| `SGLANG_SPLICE_CREATORS_CAP` | 8192 | Node-creator table size | default |
| `SGLANG_SPLICE_PLAIN_INSERT` | 0 | One node per inserted suffix (no merge edges at insert) | ON = 0 |
| `SGLANG_SPLICE_CONTENT_INDEX_ONLY` | 0 | Ablation control: plain radix tree plus content-hash index, KV copied, no DAG hops | exp: followup "Content hash" arms |
| `SGLANG_SPLICE_DISABLE_DAG_MERGE` | 0 | Older, weaker version of that control (read side only) | off |
| `SGLANG_SPLICE_STORE_OWN_COPY` | 0 | Ablation: a finished request copies borrowed slots into its own path | exp: followup "+ own copy" |
| `SGLANG_SPLICE_REPAIR_LAYERS` | unset | Keep fresh KV only in the first K layers (quality test, no speedup) | exp: Table 5 (script UNTRACED) |
| `SGLANG_SPLICE_JACCARD_SHUFFLE` | unset | Ablation: draw Jaccard values from another run | off |
| `SGLANG_SPLICE_JACCARD_DIRECT` | 0 | Use Jaccard instead of 1 − Jaccard | off |
| `SGLANG_SPLICE_TIMING` | 0 | Per-section CPU timers (`[SPLICE-TIMING]`) | exp: repair-cost, followup (Llama) |
| `SGLANG_SPLICE_TIMING_EVERY` | 10 | Seconds between timer printouts | exp: = 2 with TIMING |
| `SGLANG_SPLICE_TIMING_NOSYNC` | unset | Timers without device syncs | off |
| `SGLANG_SPLICE_DUMP_JSONL` | unset | Write one record per splice (used to count spliced tokens) | ON (path per run) |
| `SGLANG_SPLICE_TREE_SIZE_DUMP` | 0 | Dump tree KV size at each finish | ON = 1 (`run_versions_compare.sh`) |
| `SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA` | unset | Debug: rotate moved spans with plain RoPE of this θ | exp: rope `best_legacy` / `norepair_legacy` (§6.6, 7.3% vs 15.6%) |
| `SGLANG_SPLICE_SCATTER_ENABLE` | 0 | Non-contiguous KEEP/RECOMPUTE islands | off |
| `SGLANG_SPLICE_HEAD_PROBE` | 0 | Head-probe divergence score (two-round prefill) | off |
| `SGLANG_SPLICE_HEAD_PROBE_TOKENS` | 256 | Probe length | off |
| `SGLANG_SPLICE_HEAD_LO` / `_HEAD_HI` | 0.2 / 0.5 | Probe score clamp | off |
| `SGLANG_SPLICE_HEAD_PROBE_DEBUG` | 0 | Debug output | off |
| `SGLANG_SPLICE_HEAD_PROBE_DUMP_DIR` | unset | Dump probe tensors | off |
| `SGLANG_SPLICE_PROBE_SAME_ROUND` | 0 | Run probe round 1 outside the chunked slot | off |
| `SGLANG_SPLICE_GAP_PROBE` | 0 | Head probe for gap spans | off |
| `SGLANG_SPLICE_XVER` | 0 | Per-chunk drift profiles from a full recompute | off |
| `SGLANG_SPLICE_XVER_MAX_PROFILES` | 4096 | Profile cache size | off |
| `SGLANG_SPLICE_XVER_PROFILE_PATH` | unset | Load/save profiles | off |
| `SGLANG_SPLICE_JUNCTION` / `_JUNCTION_SCORE` | 0 | Compare KV just before the splice on both sides | off |
| `SGLANG_SPLICE_JUNCTION_TOKENS` | 64 | Tokens compared | off |
| `SGLANG_SPLICE_JUNCTION_LAYERS` | L/16, L/2, 3L/4 | Layers compared | off |
| `SGLANG_SPLICE_NEIGHBOR` | 0 | Score by identical preceding tokens | off |
| `SGLANG_SPLICE_NEIGHBOR_TOKENS` | 128 | Tokens compared | off |
| `SGLANG_SPLICE_EXACT_CONTEXT` | 0 | Keep a span unrepaired when its donor context matches exactly | off |
| `SGLANG_SPLICE_EDIT_REPAIR` | 0 | Recompute the first K tokens of each same-task span | off |
| `SGLANG_SPLICE_BLOCK_WEIGHTS` | unset | Offline experiment: block weights from question attention | off |
| `SGLANG_SPLICE_STUDY_BLOCKS` | unset | Offline experiment: oracle block order | off |
| `SGLANG_SPLICE_VERSION_STUDY` | 0 | Offline experiment: version-distance study | off |
| `SGLANG_SPLICE_CTX_TOKENS` | 64 | Context tokens for the version study | off |

### 6.3 RoPE (`SGLANG_ROPE_*`)

| Flag | Default | What it does | Paper |
|---|---|---|---|
| `SGLANG_ROPE_DYNAMIC_BUCKETS` | 0 | Dynamic-NTK models: one RoPE base per length bucket, so reuse within a bucket is exact | exp: Table 1 (not reproduced here) |
| `SGLANG_ROPE_DYNAMIC_FROZEN` | 0 | Treat a dynamic-NTK model as plain RoPE with the frozen max-length base | exp: Table 1 baseline |
| `SGLANG_ROPE_CROSS_BUCKET_MAX_GAP` | 0 | Allow reuse across buckets up to this gap, keys re-rotated | exp: cross-bucket study (not in the abstract) |
| `SGLANG_ROPE_CROSS_BUCKET_UPWARD_ONLY` | 0 | Cross-bucket reuse only from lower buckets | exp: cross-bucket study |
| `SGLANG_ROPE_CROSS_BUCKET_DEBUG_DONOR_FREQ` | 0 | Ablation: rotate with the donor's frequencies | exp: cross-bucket study |
| `SGLANG_ROPE_CROSS_BUCKET_LOG` | unset | Log each cross-bucket copy | exp: cross-bucket study |
| `SGLANG_ROPE_THETA` | unset | Ignored (the copy path uses the model config) | off |
| `SGLANG_ROPE_CACHE_SAFETY_MARGIN` | 256 | cos/sin cache margin (stock SGLang) | default |
| `SGLANG_ROPE_CACHE_ALIGN` | 128 | cos/sin cache alignment (stock SGLang) | default |

### 6.4 Harness variables (not engine flags)

| Variable | Used for |
|---|---|
| `SGLANG_EXPERIMENTAL_CPP_RADIX_TREE` | 1 = DAG-capable C++ tree (InfixCache arms), 0 = stock RadixAttention (arm `e`/`base`); set by `benchmark_eval.py` |
| `SGLANG_EVAL_MODEL`, `SGLANG_EVAL_MEM_FRACTION` (0.9; 0.93 for Qwen2.5-32B full), `SGLANG_EVAL_TP` | Model, KV memory share, tensor parallelism |
| `PROPER_QUESTION_FIRST` (`0` / `mixed`), `PROPER_ORDER` (`stable` / `shuffle`), `PROPER_GROUP` (4; 6 for two-turn), `PROPER_SEED` | Workload layout of `proper_concurrent_eval.py` |
| `PROPER_SEND_QPOS` (default 1) | Client sends the question position; 0 = engine detects it ("Position (engine)") |
| `PROPER_REQ_SELECT` (`random` / `score`) | Table 2 random and drift-score arms |
| `PROPER_FOLLOWUP=1`, `PROPER_FOLLOWUP_ANSWER=gold` | Two-turn workload (C7) |
| `PROPER_DUMP_PROMPTS` | Dump token-id prompts that the vLLM, LMCache and EPIC baselines replay |
| `USE_HUB_KERNELS=0` | Required in env `sglang_infixcache` |

## 7. Known issues

* `evaluation/summarize.py` (called at the end of `run_eval_after.sh`) raises `StatisticsError`
  when a cell is missing; the 5 missing Qwen2.5-32B cells trigger it, so `after_stable/summary.md`
  holds only a header. Use the figures, or `check_claims.py`, which skips missing cells.
* The first engine start in a fresh environment JIT-compiles FlashInfer kernels; its TTFT
  (≈7 s once) is not representative. The paper's queues discard nothing automatically, so warm the
  environment with `smoke` first.
* EPIC's TTFT excludes its offline passage encoding (as in the paper). EPIC's fork supports
  Llama-family models only, and Mistral-7B-v0.3 needs the tokenizer copy done by `setup-data`.
* Greedy decoding is not bit-exact across runs, so expect small F1 differences between reruns.
  The paper reports means over three seeds.
