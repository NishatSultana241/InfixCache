#!/bin/bash
# Q6: two-turn workload (as ../followup_cmp, gold answer in turn 2) on
# Mistral-7B and Qwen2.5-14B, seeds 0/1/2. Arms: full, best (InfixCache),
# best_nolink (HANG_BORROWED=0 CHAIN_TRIE=0), best_chash (content hash), base
# (stock radix tree). Llama-3-8B results: ../overhead_seeds.
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 SGLANG_CACHE_SIZE_LOG=1
export PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=6 PROPER_OWN_DISTRACTORS=2 \
       PROPER_LB_MIN_CHARS=0 PROPER_LB_MAX_CHARS=30000 PROPER_FOLLOWUP=1 PROPER_FOLLOWUP_ANSWER=gold
run() {  # run <gpu> <model> <seed> <name>
    local g=$1 m=$2 s=$3 n=$4 tag=${2##*/}; local out=$HERE/$tag/s$s/$n a=$n extra=()
    case $n in
      best)        extra=(SGLANG_DAG_INPLACE_SHARE=1) ;;
      best_nolink) a=best; extra=(SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0) ;;
      best_chash)  extra=(SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0) ;;
    esac
    mkdir -p $out
    grep -q PILOT_RESULT $out/*.log 2>/dev/null && return
    for try in 1 2; do
        until [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 20; done
        echo "$(date +%T) start $tag s$s $n try $try"
        (cd $E5 && env PROPER_SEED=$s SCRIPT=proper_concurrent_eval.py N=132 C=16 SGLANG_EVAL_MODEL=$m \
            SGLANG_EVAL_MEM_FRACTION=0.9 "${extra[@]}" DATASET=lb_2wikimqa GPUS=$g ARMS=$a \
            OUT=$(realpath --relative-to=$E5 $out) bash run_versions_compare.sh > /dev/null 2>&1)
        grep -q PILOT_RESULT $out/*.log 2>/dev/null && break
    done
    echo "$(date +%T) end $tag s$s $n $(grep -c PILOT_RESULT $out/*.log 2>/dev/null)"
}
jobs=()
for m in mistralai/Mistral-7B-Instruct-v0.3 Qwen/Qwen2.5-14B-Instruct; do
  for s in 0 1 2; do for n in best best_chash best_nolink base full; do jobs+=("$m $s $n"); done; done
done
worker() { local i=0; for j in "${jobs[@]}"; do [ $((i++ % 2)) = $1 ] && run $1 $j; done; }
worker 0 & worker 1 & wait
echo Q6_DONE
