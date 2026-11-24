#!/bin/bash
# Paper evaluation, question-after stable layout (adaptive_repair.md section
# 33): the mixed-layout evaluation (../run_eval.sh, section 26) with every
# request's question after its passages and the passages in stable order;
# everything else the same (N=128, PROPER_GROUP=4, seeds, C, arms per model).
#   models   Llama-3-8B, Qwen3-8B, Qwen2.5-32B (the paper's three)
#   GPUS     GPUs to use, default "1"; "0 1" runs one worker per GPU
#   datasets musique (QA), trec (classification), qmsum (summarization),
#            wmt16 (translation); question after, stable order
#   C        8, 16, 32, 64;  seeds 0, 1, 2
# Arms per model (what each system supports, section 26):
#   all            full (SGLang full recompute, F1 reference), best, base (trie), vllm_pc
#   Llama-3, Mistral  + epic_normal, epic_cacheblend-15, epic_kvlink-15, lmc_blendpre-15
#   Qwen3-8B          + lmc_blendpre-15
# Every replayed arm uses the same token-id prompts, dumped once per
# (model, dataset, seed) into prompts/ (this folder). Output
# <model>/<dataset>/s<seed>/c<C>/<arm>.log
# (SGLang arms also keep their splice dump), table summary.md via
# summarize.py. Finished cells are skipped on relaunch.
# Launch: setsid nohup bash run_eval_after.sh > run_eval_after.out 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
DS_DIR=$(cd "$HERE/../../.." && pwd)          # DAG_SPLICE (proper_concurrent_eval.py)
VDIR=$(cd "$DS_DIR/../vllm_with_lmcache" && pwd)
SG=/workspace/envs/sglang_orig/bin
VPY=/workspace/envs/lmcache_test/bin/python
EPY=/workspace/envs/epic/bin/python
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
MODELS=${MODELS:-"meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen3-8B Qwen/Qwen2.5-32B-Instruct"}
GPUS=${GPUS:-"1"}
DATASETS=${DATASETS:-"musique trec qmsum wmt16"}
SEEDS=${SEEDS:-"0 1 2"}
CONCS=${CONCS:-"8 16 32 64"}
mkdir -p $HERE/prompts

arms_for() {
    case $1 in
      *Llama-3*|*Mistral-7B*) echo "full best base vllm_pc epic_normal epic_cacheblend-15 epic_kvlink-15 lmc_blendpre-15" ;;
      *Qwen3*)                echo "full best base vllm_pc lmc_blendpre-15" ;;
      *)                      echo "full best base vllm_pc" ;;
    esac
}
wait_gpus() { for g in ${1//,/ }; do
    until [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done
done; }

dump() {  # dump <model> <ds> <seed> -> prints the prompt file
    local f=$HERE/prompts/${1#*/}_$2_s$3.json
    [ -s $f ] || (cd $DS_DIR && env SGLANG_EVAL_MODEL=$1 PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable \
        PROPER_GROUP=4 PROPER_SEED=$3 PROPER_DUMP_PROMPTS=$f $SG/python proper_concurrent_eval.py e 128 $2 16 \
        > /dev/null 2>&1)
    echo $f
}

cell() {  # cell <gpus> <model> <ds> <seed> <C> <arm>
    local gpus=$1 model=$2 ds=$3 seed=$4 c=$5 a=$6
    local dir=$HERE/${model#*/}/$ds/s$seed/c$c log tp=1
    log=$dir/$a.log; mkdir -p $dir
    [[ $gpus == *,* ]] && tp=2
    grep -q PILOT_RESULT $log 2>/dev/null \
        && { [ $a != best ] || [ -n "$(find $dir/sglang_best -name '*.jsonl' -size +0 2>/dev/null)" ]; } && return
    local mf=0.9; [[ $model == *32B* && $a == full ]] && mf=0.93  # radix off: more KV (qmsum OOM at 0.9)
    local prompts; prompts=$(dump $model $ds $seed)
    for try in 1 2; do
        wait_gpus $gpus
        echo "$(date +%T) start ${model#*/} $ds s$seed c$c $a gpu$gpus try $try"
        case $a in
          full|best|base)
            local extra=(); [ $a = best ] && extra=(SGLANG_DAG_INPLACE_SHARE=1)
            (cd $E5 && env PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=4 PROPER_SEED=$seed \
                SCRIPT=proper_concurrent_eval.py N=128 C=$c SGLANG_EVAL_MODEL=$model SGLANG_EVAL_MEM_FRACTION=$mf \
                SGLANG_EVAL_TP=$tp "${extra[@]}" DATASET=$ds GPUS=$gpus ARMS=$a \
                OUT=$(realpath --relative-to=$E5 $dir/sglang_$a) \
                bash run_versions_compare.sh > $dir/$a.queue 2>&1)
            cp $dir/sglang_$a/${a}_gpu*.log $log 2>/dev/null ;;
          vllm_pc)
            local pool; pool=$(python3 -c "import json
for l in open('$dir/base.log'):
    if l.startswith('PILOT_RESULT'): print(json.loads(l[13:])['max_total_num_tokens'])" 2>/dev/null)
            (cd $VDIR && PATH=$(dirname $VPY):/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=$gpus \
                VLLM_GPU_UTIL=0.9 VLLM_KV_TOKENS=${pool:-0} VLLM_TP=$tp \
                $VPY proper_concurrent_vllm_eval.py prefix_cache $prompts $c) > $log 2>&1 ;;
          lmc_*)
            (cd $VDIR && PATH=$(dirname $VPY):/usr/local/cuda-13.0/bin:$PATH CUDA_VISIBLE_DEVICES=$gpus \
                VLLM_GPU_UTIL=0.9 VLLM_KV_TOKENS=0 VLLM_TP=$tp \
                $VPY proper_concurrent_vllm_eval.py $a $prompts $c) > $log 2>&1 ;;
          epic_*)
            (cd $VDIR && PATH=$(dirname $EPY):/usr/local/cuda-12.5/bin:$PATH CUDA_VISIBLE_DEVICES=$gpus \
                EPIC_GPU_UTIL=0.9 EPIC_PROMPTS=$prompts \
                $EPY epic_bucketed_native_eval.py ${a#epic_} 128 $ds $c) > $log 2>&1 ;;
        esac
        grep -q PILOT_RESULT $log 2>/dev/null && break
        sleep 60
    done
    echo "$(date +%T) end ${model#*/} $ds s$seed c$c $a $(grep -c PILOT_RESULT $log 2>/dev/null)"
}

job() {  # job <gpus> <model> <ds> <seed>: every C and arm of one cell group
    for c in $CONCS; do for a in $(arms_for $2); do cell $1 $2 $3 $4 $c $a; done; done
}

single=(); multi=()
for seed in $SEEDS; do for ds in $DATASETS; do for m in $MODELS; do
    [[ $m == *Mixtral* ]] && multi+=("$m|$ds|$seed") || single+=("$m|$ds|$seed")
done; done; done
ng=$(wc -w <<< "$GPUS")
worker() {  # worker <gpu> <index>: every ng-th single-GPU job
    local i=0
    for j in "${single[@]}"; do
        if [ $((i % ng)) = $2 ]; then IFS='|' read m ds seed <<< "$j"; job $1 $m $ds $seed; fi
        i=$((i + 1))
    done
}
k=0; for g in $GPUS; do worker $g $k & k=$((k + 1)); done
wait

$SG/python $HERE/../summarize.py $HERE > $HERE/summary.md
echo EVAL_AFTER_DONE
