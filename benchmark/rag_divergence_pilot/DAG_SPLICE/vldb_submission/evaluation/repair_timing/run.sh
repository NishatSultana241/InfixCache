#!/bin/bash
# Repair-mechanism cost, measured directly instead of inferred from TTFT.
# Same workload as ../../experiment5/vllm_cmp/musique_{llama3,mistral}
# (mixed question position, shuffled order, N=128 C=16, group 4, seed 0),
# GPU 1 only, one arm at a time:
#   best          InfixCache arm best, SGLANG_SPLICE_TIMING=1 (lookup, insert,
#                 question position, walk plan, fold [GPU synced], gap search)
#   epic_normal   EPIC full prefill (per-request prefill_ms baseline)
#   epic_kvlink-15 / epic_cacheblend-15   EPIC_TIMING=1: plan_ms, install_ms
#                 (donor H2D + gather), select_ms (CacheBlend check layers),
#                 prefill_ms (fused prefill forward)
# Output <model>/<arm>.log, table in summary.md.
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
VDIR=$(cd "$E5/../../../vllm_with_lmcache" && pwd)
EPY=/workspace/envs/epic/bin/python
G=1
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
run() {  # run <mtag> <model> <arm>
    local out=$HERE/$1 log=$HERE/$1/$3.log; mkdir -p $out
    grep -q PILOT_RESULT $log 2>/dev/null && return
    for try in 1 2; do
        until [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done
        echo "$(date +%T) start $1 $3 try $try"
        case $3 in
          best)
            (cd $E5 && env SGLANG_SPLICE_TIMING=1 SGLANG_SPLICE_TIMING_EVERY=2 SGLANG_DAG_INPLACE_SHARE=1 \
                PROPER_QUESTION_FIRST=mixed PROPER_ORDER=shuffle PROPER_GROUP=4 SCRIPT=proper_concurrent_eval.py \
                N=128 C=16 SGLANG_EVAL_MODEL=$2 SGLANG_EVAL_MEM_FRACTION=0.9 \
                DATASET=musique GPUS=$G ARMS=best OUT=$(realpath --relative-to=$E5 $out/sglang_best) \
                bash run_versions_compare.sh > $out/best.queue 2>&1)
            cp $out/sglang_best/best_gpu$G.log $log 2>/dev/null ;;
          epic_*)
            (cd $VDIR && PATH=$(dirname $EPY):/usr/local/cuda-12.5/bin:$PATH CUDA_VISIBLE_DEVICES=$G \
                EPIC_TIMING=1 EPIC_GPU_UTIL=0.9 EPIC_PROMPTS=$E5/vllm_cmp/prompts_musique_$1.json \
                $EPY epic_bucketed_native_eval.py ${3#epic_} 128 musique 16) > $log 2>&1 ;;
        esac
        grep -q PILOT_RESULT $log 2>/dev/null && break
        sleep 60
    done
    echo "$(date +%T) end $1 $3 $(grep -c PILOT_RESULT $log 2>/dev/null)"
}
for m in "llama3 meta-llama/Meta-Llama-3-8B-Instruct" "mistral mistralai/Mistral-7B-Instruct-v0.3"; do
    for a in best epic_normal epic_kvlink-15 epic_cacheblend-15; do run $m $a; done
done
python3 $HERE/summarize.py $HERE > $HERE/summary.md
cat $HERE/summary.md
echo REPAIR_TIMING_DONE
