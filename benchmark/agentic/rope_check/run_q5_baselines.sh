#!/bin/bash
# Q5 (scaled RoPE) on this machine (jrs2) with the baselines added. The paper's
# Q5 cell: MuSiQue, mixed layout, shuffled, N=128, group 4, C=16, seed 0, for
# Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct + YaRN x4 (one lane each). Runs
# alongside the Q6 rerun (multiagent/run_regen_all.sh): every GPU job goes to
# whichever GPU is free (../gpu_lock.sh), never two jobs on one GPU.
# Per model: SGLang a (full), e (Radix), best (InfixCache, copy path) via
# run_e2e.sh -- rerun here so every system's TTFT comes from the same GPUs --
# then, on the same token-id prompts (PROPER_DUMP_PROMPTS):
#   vllm_pc          vLLM APC, KV pool capped to SGLang's (from e.log)
#   lmc_blendpre-15  LMCache CacheBlend 15%, segments precomputed (its own setting)
#   epic_kvlink-15   EPIC LegoLink 15% (Llama only: EPIC patches only llama.py)
# Output: results/rope/e2e/<TAG>-jrs2/musique/s0/c16/<arm>.log (PILOT_RESULT).
# Restartable: finished arms are skipped.
# Launch: setsid nohup bash run_q5_baselines.sh > ../results/rope/e2e/q5_baselines.out 2>&1 < /dev/null &
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DS=$(cd "$HERE/../../rag_divergence_pilot/DAG_SPLICE" && pwd)
VDIR=$(cd "$DS/../vllm_with_lmcache" && pwd)
ENVS=/workspace/envs
export PY=$ENVS/sglang_infixcache/bin/python
VPY=$ENVS/lmcache_test/bin/python
EPY=$ENVS/epic/bin/python
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
# FlashInfer JIT needs ninja and nvcc (as run_ntk_e2e.sh); baselines prepend their own env's bin
export PATH=$ENVS/sglang_infixcache/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
YARN_DIR=/workspace/models/Qwen2.5-7B-Instruct-yarn4

source $HERE/../gpu_lock.sh

# Qwen2.5-7B + YaRN x4 (rope_scaling as in part1_rope_check.load_config)
until grep -q DL_DONE /workspace/hf_cache/qwen25_7b_download.log 2>/dev/null; do sleep 60; done
if [ ! -s $YARN_DIR/config.json ]; then
    SNAP=$(ls -d $HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/ | head -1)
    mkdir -p $YARN_DIR
    for f in $SNAP/*; do [ "$(basename $f)" = config.json ] || ln -sf $(readlink -f $f) $YARN_DIR/$(basename $f); done
    $PY -c "
import json; d = json.load(open('$SNAP/config.json'))
d['rope_scaling'] = {'type': 'yarn', 'factor': 4.0, 'original_max_position_embeddings': 32768}
json.dump(d, open('$YARN_DIR/config.json', 'w'), indent=2)"
fi

lane() {  # lane <model> <tag> <baseline arms>
    local model=$1 tag=$2-jrs2 arms=$3
    local out=$HERE/../results/rope/e2e/$tag/musique/s0/c16
    mkdir -p $out
    for arm in a e best; do  # one GPU job per arm (run_e2e.sh skips finished arms)
        MODEL=$model TAG=$tag on_free_gpu bash $HERE/run_e2e.sh $arm
    done
    local prompts=$out/prompts.json
    [ -s $prompts ] || (cd $DS && env SGLANG_EVAL_MODEL=$model PROPER_QUESTION_FIRST=mixed PROPER_ORDER=shuffle \
        PROPER_GROUP=4 PROPER_SEED=0 PROPER_DUMP_PROMPTS=$prompts $PY proper_concurrent_eval.py e 128 musique 16 \
        > $out/dump.log 2>&1)
    [ -s $prompts ] || { echo "dump failed for $tag"; tail -5 $out/dump.log; return; }
    local pool; pool=$($PY -c "import json
for l in open('$out/e.log'):
    if l.startswith('PILOT_RESULT'): print(json.loads(l[13:])['max_total_num_tokens'])" 2>/dev/null)
    for a in $arms; do
        local log=$out/$a.log
        grep -q PILOT_RESULT $log 2>/dev/null && continue
        for try in 1 2; do
            echo "$(date '+%F %T') start $tag $a try $try"
            case $a in
              vllm_pc)
                (cd $VDIR && PATH=$(dirname $VPY):/usr/local/cuda-13.0/bin:$PATH \
                    VLLM_EVAL_MODEL=$model VLLM_GPU_UTIL=0.9 VLLM_KV_TOKENS=${pool:-0} VLLM_TP=1 \
                    on_free_gpu $VPY proper_concurrent_vllm_eval.py prefix_cache $prompts 16) > $log 2>&1 ;;
              lmc_*)
                (cd $VDIR && PATH=$(dirname $VPY):/usr/local/cuda-13.0/bin:$PATH \
                    VLLM_EVAL_MODEL=$model VLLM_GPU_UTIL=0.9 VLLM_KV_TOKENS=0 VLLM_TP=1 \
                    on_free_gpu $VPY proper_concurrent_vllm_eval.py $a $prompts 16) > $log 2>&1 ;;
              epic_*)
                (cd $VDIR && PATH=$(dirname $EPY):/usr/local/cuda-12.5/bin:$PATH CUDA_HOME=/usr/local/cuda-12.5 \
                    EPIC_GPU_UTIL=0.9 EPIC_PROMPTS=$prompts \
                    on_free_gpu $EPY epic_bucketed_native_eval.py ${a#epic_} 128 musique 16) > $log 2>&1 ;;
            esac
            grep -q PILOT_RESULT $log && break
            sleep 60
        done
        echo "$(date '+%F %T') end $tag $a ok=$(grep -c PILOT_RESULT $log)"
    done
}

lane meta-llama/Llama-3.1-8B-Instruct Llama-3.1-8B-Instruct "vllm_pc lmc_blendpre-15 epic_kvlink-15" \
    > $HERE/../results/rope/e2e/q5_lane_llama.out 2>&1 &
lane $YARN_DIR Qwen2.5-7B-Instruct-yarn4 "vllm_pc lmc_blendpre-15" \
    > $HERE/../results/rope/e2e/q5_lane_qwen.out 2>&1 &
wait
echo "$(date '+%F %T') Q5_DONE"
