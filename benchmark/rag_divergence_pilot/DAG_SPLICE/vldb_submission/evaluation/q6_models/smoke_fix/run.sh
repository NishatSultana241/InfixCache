#!/bin/bash
# Smoke test of the turn-2 fixes (adaptive_repair.md section 32a): Mistral-7B
# s0, Q6 env (../run.sh), arm best (fixed tree + held-head copy) only, on
# GPU 1. Radix reference: ../Mistral-7B-Instruct-v0.3/s0/base.
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../../experiment5" && pwd)
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 SGLANG_CACHE_SIZE_LOG=1
export PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=6 PROPER_OWN_DISTRACTORS=2 \
       PROPER_LB_MIN_CHARS=0 PROPER_LB_MAX_CHARS=30000 PROPER_FOLLOWUP=1 PROPER_FOLLOWUP_ANSWER=gold
run() {  # run <gpu> <arm> <name> [env...]
    local g=$1 a=$2 n=$3; shift 3; local out=$HERE/$n
    mkdir -p $out
    echo "$(date +%T) start $n"
    (cd $E5 && env PROPER_SEED=0 SCRIPT=proper_concurrent_eval.py N=132 C=16 \
        SGLANG_EVAL_MODEL=mistralai/Mistral-7B-Instruct-v0.3 SGLANG_EVAL_MEM_FRACTION=0.9 "$@" \
        DATASET=lb_2wikimqa GPUS=$g ARMS=$a OUT=$(realpath --relative-to=$E5 $out) \
        bash run_versions_compare.sh > $out/run.out 2>&1)
    echo "$(date +%T) end $n $(grep -c PILOT_RESULT $out/*.log 2>/dev/null)"
}
[ -z "$1" ] && run 1 best best SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_WALK_DEBUG=1
# diagnostic: question-after requests recompute every reused chunk (exact KV);
# if turn-2 F1 rises to base, the drop is unrepaired borrowed passages
[ "$1" = r1 ] && run 1 best best_r1 SGLANG_DAG_INPLACE_SHARE=1 PROPER_RMIN_QAFTER=1 PROPER_RMAX_QAFTER=1
# repair only on the follow-up: turn 1 at 0%, turn 2's reused chunks at r
if [ "$1" = t2 ]; then
  for r in 1 0.5; do run 1 best best_t2_$r SGLANG_DAG_INPLACE_SHARE=1 PROPER_TURN2_BUDGET=$r; done
fi
# background repair during a 3 s think time (section 32d); every arm gets the
# same think time
if [ "$1" = bg ]; then
  run 1 base base_think3 PROPER_THINK_S=3
  run 1 best best_think3 SGLANG_DAG_INPLACE_SHARE=1 PROPER_THINK_S=3
  run 1 best best_bg_think3 SGLANG_DAG_INPLACE_SHARE=1 PROPER_THINK_S=3 PROPER_BG_REPAIR=1
fi
echo SMOKE_DONE
