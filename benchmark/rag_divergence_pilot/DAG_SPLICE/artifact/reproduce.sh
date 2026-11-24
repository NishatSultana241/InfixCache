#!/bin/bash
# InfixCache artifact: one subcommand per paper claim. See README.md.
#
#   bash reproduce.sh <subcommand>
#   setsid nohup bash reproduce.sh <subcommand> > logs/<subcommand>.nohup 2>&1 < /dev/null &
#
# Subcommands
#   setup-data   download models + datasets into $HF_HOME (no GPU)
#   smoke        ~10 min single-GPU sanity run (InfixCache vs RadixAttention)
#   eval         C3, C4 (+ Q4 quality): Figures 5-7, 10        2 GPUs, ~23 GPU-h
#   ablation     C1, C2: Table 2                                  2 GPUs, ~18 GPU-h
#   repair-cost  C5: repair-mechanism cost vs EPIC                GPU 1
#   serving      C6: live serving, Figures 8-9                    1 GPU, ~3.5 h
#   followup     C7: two-turn workload, Table 3                   2 GPUs
#   rope         C8: scaled RoPE vs baselines, Figure 11          1-2 GPUs
#   check        recompute every claim from the result files (no GPU)
#   all          everything above except setup-data and smoke, in order
#
# Every subcommand
#   - calls the paper's own queue script, which skips each cell whose log
#     already holds a PILOT_RESULT line (or whose output file exists), so a
#     relaunch only runs what is missing;
#   - writes logs/<subcommand>.out and, when the queue's DONE marker shows up,
#     logs/<subcommand>.done; a subcommand with a .done stamp is skipped
#     (FORCE=1 runs it again, which still skips finished cells);
#   - holds logs/<subcommand>.lock, so two copies of one subcommand never run.
#
# Paths (override by exporting them before the call). The queue scripts
# hard-code the paper machine's paths; when yours differ, each script is run
# from a path-substituted copy written next to it (.<name>.artifact.sh), and
# the original is never edited.
set -u
ART=$(cd "$(dirname "$0")" && pwd)
DS=$(cd "$ART/.." && pwd)                                  # DAG_SPLICE
REPO=$(cd "$DS/../../.." && pwd)
VS=$DS/vldb_submission
EV=$VS/evaluation
AG=$REPO/benchmark/agentic

PAPER_ENVS=/workspace/envs
PAPER_HF=/workspace/hf_cache
PAPER_MODELS=/workspace/models
PAPER_CUDA13=/usr/local/cuda-13.0
PAPER_CUDA12=/usr/local/cuda-12.5
PAPER_REPO=/workspace/InfixCache

CONDA_ENVS=${CONDA_ENVS:-$PAPER_ENVS}        # holds sglang_orig, sglang_infixcache, lmcache_test, epic
export HF_HOME=${HF_HOME:-$PAPER_HF}
MODELS_DIR=${MODELS_DIR:-$PAPER_MODELS}      # Qwen2.5-7B-Instruct-yarn4 is built here (rope)
CUDA13=${CUDA13:-$PAPER_CUDA13}              # SGLang / vLLM / LMCache (FlashInfer JIT)
CUDA12=${CUDA12:-$PAPER_CUDA12}              # EPIC (torch 2.5.1+cu121)
GPU=${GPU:-0}                                # smoke, serving
EVAL_GPUS=${EVAL_GPUS:-"0 1"}                # eval workers (the paper ran GPUS="1")

SG=$CONDA_ENVS/sglang_orig/bin
export PATH=$SG:$CUDA13/bin:$PATH CUDA_HOME=$CUDA13
export E=$CONDA_ENVS/sglang_orig               # read by experiment5/run_versions_compare.sh
export GPU_LOCK_DIR=${GPU_LOCK_DIR:-$AG/.gpu_locks}   # read by agentic/gpu_lock.sh
export USE_HUB_KERNELS=0                       # needed by sglang_infixcache (rope)
# SGLANG_DAG_SPLIT_FIX: benchmark_eval.py sets it to 1 for arm best, and every
# paper result used it. Export SGLANG_DAG_SPLIT_FIX=0 before calling this
# script to turn it off (results will then differ from the paper's).

mkdir -p "$ART/logs"
log() { echo "$(date '+%F %T') [reproduce] $*"; }

localize() {  # localize <script>: print the script to run (original, or a path-substituted copy)
    local s=$1
    if [ "$CONDA_ENVS" = "$PAPER_ENVS" ] && [ "$HF_HOME" = "$PAPER_HF" ] && [ "$MODELS_DIR" = "$PAPER_MODELS" ] \
       && [ "$CUDA13" = "$PAPER_CUDA13" ] && [ "$CUDA12" = "$PAPER_CUDA12" ] && [ "$REPO" = "$PAPER_REPO" ]; then
        echo "$s"; return
    fi
    local c; c=$(dirname "$s")/.$(basename "$s" .sh).artifact.sh
    sed -e "s#$PAPER_ENVS#$CONDA_ENVS#g" -e "s#$PAPER_HF#$HF_HOME#g" -e "s#$PAPER_MODELS#$MODELS_DIR#g" \
        -e "s#$PAPER_CUDA13#$CUDA13#g" -e "s#$PAPER_CUDA12#$CUDA12#g" -e "s#$PAPER_REPO#$REPO#g" "$s" > "$c"
    echo "$c"
}

need_gpus() {  # need_gpus <n>
    local have; have=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "$have" -ge "$1" ] || { log "needs $1 GPU(s), found $have"; exit 1; }
}

# run_queue <name> <marker> <outfile> <script> [env...]: run a queue script with
# its output in <outfile> (some queues wait for each other's markers there).
run_queue() {
    local name=$1 marker=$2 out=$3 script=$4; shift 4
    if grep -q "$marker" "$out" 2>/dev/null && [ -z "${FORCE:-}" ]; then
        log "$name: $marker already in $out, skipping"; return 0
    fi
    local s; s=$(localize "$script")
    log "$name: bash $s  (log $out)"
    (cd "$(dirname "$script")" && env "$@" bash "$s" >> "$out" 2>&1 < /dev/null)
    grep -q "$marker" "$out" 2>/dev/null && log "$name: $marker" || { log "$name: no $marker in $out"; return 1; }
}

# ------------------------------------------------------------------ data
cmd_setup_data() {
    local models="meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen3-8B Qwen/Qwen2.5-32B-Instruct
                  Qwen/Qwen2.5-14B-Instruct mistralai/Mistral-7B-Instruct-v0.3
                  meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen2.5-7B-Instruct"
    for m in $models; do
        HF_HUB_OFFLINE=0 $SG/hf download $m > /dev/null && log "model ready $m" || log "DOWNLOAD FAILED $m"
    done
    # Mistral-7B-v0.3 (EPIC path) needs tokenizer.model next to tokenizer.model.v3
    local snap; snap=$(ls -d $HF_HOME/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/*/ 2>/dev/null | head -1)
    [ -n "$snap" ] && [ ! -e $snap/tokenizer.model ] && [ -e $snap/tokenizer.model.v3 ] \
        && cp $snap/tokenizer.model.v3 $snap/tokenizer.model && log "copied Mistral tokenizer.model"
    # run_q5_baselines.sh waits for this marker before it builds the YaRN x4 config
    grep -q DL_DONE $HF_HOME/qwen25_7b_download.log 2>/dev/null || echo DL_DONE >> $HF_HOME/qwen25_7b_download.log
    # HF datasets used by proper_concurrent_eval.py / benchmark_eval.py
    HF_HUB_OFFLINE=0 $SG/python - <<'EOF'
from datasets import load_dataset
for args in [("dgslibisey/MuSiQue",), ("SetFit/TREC-QC",), ("wmt/wmt16", "de-en"),
             ("hotpotqa/hotpot_qa", "distractor"), ("voidful/2WikiMultihopQA",)]:
    load_dataset(*args); print("dataset ready", args[0], flush=True)
EOF
    # LongBench (QMSum, 2WikiMultihopQA) is read from DAG_SPLICE/data/longbench/data/*.jsonl
    local lb=$DS/data/longbench
    if [ ! -s $lb/data/qmsum.jsonl ]; then
        mkdir -p $lb
        HF_HUB_OFFLINE=0 $SG/hf download THUDM/LongBench data.zip --repo-type dataset --local-dir $lb > /dev/null \
            && (cd $lb && unzip -oq data.zip) && log "LongBench ready" || log "LONGBENCH DOWNLOAD FAILED"
    fi
}

# ------------------------------------------------------------------ smoke
# InfixCache (arm best) vs SGLang RadixAttention (arm e) on Llama-3-8B MuSiQue,
# question after its passages, N=32 requests in groups of 4, concurrency 8.
cmd_smoke() {
    need_gpus 1
    local out=$ART/smoke E5=$VS/experiment5
    mkdir -p $out
    for a in base best; do
        if grep -q PILOT_RESULT $out/${a}_gpu$GPU.log 2>/dev/null; then log "smoke $a done, skipping"; continue; fi
        log "smoke: arm $a on GPU $GPU"
        (cd $E5 && env HF_HUB_OFFLINE=1 SGLANG_DAG_INPLACE_SHARE=$([ $a = best ] && echo 1 || echo 0) \
            PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=4 PROPER_SEED=0 \
            SCRIPT=proper_concurrent_eval.py N=32 C=8 SGLANG_EVAL_MODEL=meta-llama/Meta-Llama-3-8B-Instruct \
            SGLANG_EVAL_MEM_FRACTION=0.9 DATASET=musique GPUS=$GPU ARMS=$a \
            OUT=$(realpath --relative-to=$E5 $out) bash run_versions_compare.sh < /dev/null)
    done
    $SG/python - "$out" "$GPU" <<'EOF'
import json, statistics as st, sys
out, g = sys.argv[1], sys.argv[2]
def load(a):
    for l in open(f"{out}/{a}_gpu{g}.log", errors="ignore"):
        if l.startswith("PILOT_RESULT"):
            return json.loads(l[13:])
r = {a: load(a) for a in ("base", "best")}
ok = all(r.values())
print("| arm | TTFT s (wave 2) | E2E s (wave 2) | F1 (wave 2) | cached tokens/req (engine count) | splice events |")
print("|---|---|---|---|---|---|")
for a, d in r.items():
    if not d:
        print(f"| {a} | MISSING | | | | |"); continue
    w = [x for x in d["results"] if x["wave"] == 2]
    print(f"| {a} | {st.mean(x['ttft_s'] for x in w):.3f} | {st.mean(x['latency_s'] for x in w):.3f} | "
          f"{st.mean(x['f1'] for x in w):.3f} | {st.mean(x.get('cached_tokens') or 0 for x in w):.0f} | "
          f"{d.get('wave2', {}).get('n_splice_events', d.get('n_splice_events', '-'))} |")
print("SMOKE_OK" if ok else "SMOKE_FAILED")
EOF
}

# ------------------------------------------------------------------ claims
cmd_eval() {        # C3, C4, Q4: question-after evaluation, 3 models x 4 tasks x 4 C x 3 seeds
    need_gpus 1
    run_queue eval EVAL_AFTER_DONE $EV/after_stable/run_eval_after.out $EV/after_stable/run_eval_after.sh \
        GPUS="$EVAL_GPUS" || return 1
    (cd $EV && $SG/python plot_eval_grid.py after_stable && $SG/python plot_eval_pareto.py after_stable) \
        >> $ART/logs/eval.plots.out 2>&1 && log "eval: figures in $EV/after_stable/plots"
}

cmd_ablation() {    # C1, C2: Table 2
    need_gpus 2
    run_queue ablation ABLATION2_DONE $VS/Ablation2_questionPosition/run_ablation.out \
        $VS/Ablation2_questionPosition/run_ablation.sh
}

cmd_repair_cost() { # C5: InfixCache hot path vs EPIC mechanism (GPU 1, as in the paper)
    need_gpus 2
    run_queue repair-cost REPAIR_TIMING_DONE $EV/repair_timing/run.out $EV/repair_timing/run.sh || return 1
    run_queue repair-cost2 REPAIR_TIMING2_DONE $EV/repair_timing/run2.out $EV/repair_timing/run2.sh || return 1
    log "repair-cost: $EV/repair_timing/summary.md"
}

cmd_serving() {     # C6: Poisson arrivals, 2-16 req/s
    need_gpus 1
    ls $EV/serving_after/prompts/*_musique.jsonl > /dev/null 2>&1 \
        || (cd $EV/serving_after && $SG/python export_prompts.py) >> $ART/logs/serving.out 2>&1
    run_queue serving SERVING_DONE $EV/serving_after/run_serving.out $EV/serving_after/run_serving.sh GPU=$GPU \
        || return 1
    (cd $EV/serving_after && $SG/python plot_serving.py) >> $ART/logs/serving.out 2>&1 \
        && log "serving: $EV/serving_after/serving_ttft.pdf, serving_table.tex"
}

cmd_followup() {    # C7: two-turn workload (needs SGLANG_SPLICE_CHAIN_TRIE=1, on by default for arm best)
    need_gpus 2
    export SGLANG_SPLICE_CHAIN_TRIE=1   # arm best's default; the *_nolink / chash arms set it to 0 themselves
    run_queue followup-llama OVERHEAD_DONE $EV/overhead_seeds/run.out $EV/overhead_seeds/run.sh || return 1
    run_queue followup-models Q6_DONE $EV/q6_models/run.out $EV/q6_models/run.sh || return 1
    run_queue followup-link CHASH_LINK_DONE $EV/chash_link/run_full.out $EV/chash_link/run.sh \
        GPU=0 SMOKE=0 ARM=chash_link || return 1
    run_queue followup-own CHASH_OWN_DONE $EV/chash_link/run_own_full.out $EV/chash_link/run.sh \
        GPU=0 SMOKE=0 ARM=chash_own || return 1
    (cd $EV/chash_link && $SG/python summarize.py > summary.md) && log "followup: $EV/chash_link/summary.md"
}

cmd_rope() {        # C8: Llama-3.1-8B and Qwen2.5-7B YaRN x4 vs vLLM APC, CacheBlend, EPIC
    need_gpus 1
    export GPU_POOL=${GPU_POOL:-"0 1"}
    run_queue rope Q5_DONE $AG/results/rope/e2e/q5_baselines.out $AG/rope_check/run_q5_baselines.sh || return 1
    (cd $AG/results/rope/e2e && $SG/python plot_q5_all.py > q5_table.md) \
        && log "rope: $AG/results/rope/e2e/q5_table.md, q5_scaled_rope_all.pdf"
}

cmd_check() {
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 $SG/python $ART/check_claims.py "$@"
}

# ------------------------------------------------------------------ dispatch
sub=${1:-}; shift || true
case $sub in
  setup-data|smoke|eval|ablation|repair-cost|serving|followup|rope|check) ;;
  all) for s in eval ablation repair-cost serving followup rope; do bash "$0" $s; done
       bash "$0" check; exit ;;
  *) sed -n '2,32p' "$0"; exit 1 ;;
esac
[ $sub = check ] && { cmd_check "$@"; exit; }

stamp=$ART/logs/$sub.done
if [ -e $stamp ] && [ -z "${FORCE:-}" ]; then log "$sub finished earlier ($stamp); FORCE=1 to rerun"; exit 0; fi
exec 9> $ART/logs/$sub.lock
flock -n 9 || { log "another '$sub' is running (logs/$sub.lock)"; exit 1; }
log "start $sub  (CONDA_ENVS=$CONDA_ENVS HF_HOME=$HF_HOME)"
if "cmd_${sub//-/_}" "$@" 2>&1 | tee -a $ART/logs/$sub.out; [ ${PIPESTATUS[0]} = 0 ]; then
    date '+%F %T' > $stamp; log "done $sub"
else
    log "$sub FAILED (see logs/$sub.out and the queue log it names)"; exit 1
fi
