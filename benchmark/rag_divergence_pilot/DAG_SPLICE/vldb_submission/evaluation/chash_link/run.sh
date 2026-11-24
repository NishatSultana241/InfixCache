#!/bin/bash
# Content hash + linking (2026-10-27): is the returning-request gain (paper Q6,
# Table 10) from DAG hops at lookup, or only from linking a finished request's
# path through the slots it borrowed? Arm chash_link = content-hash index
# (SGLANG_SPLICE_CONTENT_INDEX_ONLY=1, plain insert, no lookup-time DAG hops)
# with linking on (SGLANG_DAG_HANG_BORROWED=1, SGLANG_SPLICE_CHAIN_TRIE=1).
# The link gives the borrowed node a second parent edge (tree_v2.cpp, safe
# insert step 2), so it still needs multi-parent nodes. Same two-turn workload
# and env as ../q6_models/run.sh; its best / best_chash logs are the reference.
# SMOKE=1 (default): Mistral-7B seed 0 only. SMOKE=0: Mistral-7B and
# Qwen2.5-14B, seeds 0-2.
# Launch: GPU=0 setsid nohup bash run.sh > run.out 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 SGLANG_CACHE_SIZE_LOG=1
export PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=6 PROPER_OWN_DISTRACTORS=2 \
       PROPER_LB_MIN_CHARS=0 PROPER_LB_MAX_CHARS=30000 PROPER_FOLLOWUP=1 PROPER_FOLLOWUP_ANSWER=gold
GPU=${GPU:?set GPU}; SMOKE=${SMOKE:-1}
# ARM=chash_copy (2026-10-27): content hash that stores its own copy -- in-place
# sharing off, so reused passages are copied into the request's own slots and
# the finished request's whole prompt is inserted as its own radix path (no
# linking, no multi-parent nodes): the memory-for-speed alternative to the DAG.
ARM=${ARM:-chash_link}
case $ARM in
  chash_link) ARM_ENV=(SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=1 SGLANG_SPLICE_CHAIN_TRIE=1) ;;
  chash_copy) ARM_ENV=(SGLANG_DAG_INPLACE_SHARE=0 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0) ;;
  # chash_own: the fair version of chash_copy -- in-place sharing on (turn 1 as
  # content hash), and only at finish the borrowed slots are copied into the
  # request's own (SGLANG_SPLICE_STORE_OWN_COPY, radix_cache_cpp.py)
  chash_own)  ARM_ENV=(SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0
                       SGLANG_SPLICE_STORE_OWN_COPY=1) ;;
  *) echo "unknown ARM=$ARM"; exit 1 ;;
esac
run() {  # run <model> <seed>
    local m=$1 s=$2 tag=${1##*/}; local out=$HERE/$tag/s$s/$ARM timing=()
    # Llama-3-8B references (../overhead_seeds) ran with CPU timing on: match it
    [[ $m == *Llama-3* ]] && timing=(SGLANG_SPLICE_TIMING=1 SGLANG_SPLICE_TIMING_EVERY=2)
    mkdir -p $out
    grep -q PILOT_RESULT $out/*.log 2>/dev/null && return
    for try in 1 2; do
        until [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 20; done
        echo "$(date +%T) start $tag s$s $ARM try $try"
        (cd $E5 && env PROPER_SEED=$s SCRIPT=proper_concurrent_eval.py N=132 C=16 SGLANG_EVAL_MODEL=$m \
            SGLANG_EVAL_MEM_FRACTION=0.9 "${ARM_ENV[@]}" "${timing[@]}" DATASET=lb_2wikimqa GPUS=$GPU \
            ARMS=best_chash OUT=$(realpath --relative-to=$E5 $out) bash run_versions_compare.sh > /dev/null 2>&1)
        grep -q PILOT_RESULT $out/*.log 2>/dev/null && break
    done
    echo "$(date +%T) end $tag s$s $ARM $(grep -c PILOT_RESULT $out/*.log 2>/dev/null)"
}
if [ "$SMOKE" = 1 ]; then
    run mistralai/Mistral-7B-Instruct-v0.3 0
elif [ "$SMOKE" = 2 ]; then  # the models where InfixCache leads most (seed 0)
    run meta-llama/Meta-Llama-3-8B-Instruct 0
    run Qwen/Qwen2.5-14B-Instruct 0
else  # seeds as the references: Llama ../overhead_seeds 0/4/7, others ../q6_models 0-2
    for s in 0 4 7; do run meta-llama/Meta-Llama-3-8B-Instruct $s; done
    for m in Qwen/Qwen2.5-14B-Instruct mistralai/Mistral-7B-Instruct-v0.3; do
        for s in 0 1 2; do run $m $s; done
    done
fi
echo "${ARM^^}_DONE"
