#!/bin/bash
# Part 2.5 end-to-end cell: MuSiQue, mixed layout, shuffled, N=128, group 4,
# C=16, seed 0 -- the paper's cell (vldb_submission/evaluation/run_eval.sh),
# on one A100 with the FlashInfer backend (the A100 default).
#   arms: a (full recompute, F1 reference), e (SGLang radix), best (InfixCache)
#   best runs the copy path (SGLANG_DAG_INPLACE_SHARE=0): the fused in-kernel
#   RoPE cannot express llama3 / YaRN, and in-place is refused for them.
#   best_legacy: best with the pre-fix copy path (plain RoPE, theta=$LEGACY_THETA).
# Usage: MODEL=... TAG=... bash run_e2e.sh [arms...]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DS=$(cd "$HERE/../../rag_divergence_pilot/DAG_SPLICE" && pwd)
PY=${PY:-/venv/infixcache/bin/python}
export HF_HOME=${HF_HOME:-/workspace/.hf_home}
MODEL=${MODEL:?}; TAG=${TAG:?}; N=${N:-128}; C=${C:-16}; SEED=${SEED:-0}; DATASET=${DATASET:-musique}
OUT=$HERE/../results/rope/e2e/$TAG/$DATASET/s$SEED/c$C
mkdir -p $OUT
ARMS=${*:-"a e best"}
COMMIT=$(git -C $HERE rev-parse --short HEAD)$(git -C $HERE diff --quiet || echo "+dirty")
for arm in $ARMS; do
    log=$OUT/$arm.log
    grep -q PILOT_RESULT $log 2>/dev/null && { echo "skip $arm"; continue; }
    letter=$arm; extra=()
    case $arm in
      best) extra=(SGLANG_DAG_INPLACE_SHARE=0) ;;
      best_legacy) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=0 SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA=${LEGACY_THETA:-1000000.0}) ;;
      best_inplace) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=1) ;;
      # reuse every span unrepaired (per-request budgets 0): RoPE errors are not masked by repair
      norepair) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=0 PROPER_RMAX_QFIRST=0 PROPER_RMIN_QFIRST=0
                                    PROPER_RMAX_QAFTER=0 PROPER_RMIN_QAFTER=0) ;;
      norepair_legacy) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=0 PROPER_RMAX_QFIRST=0 PROPER_RMIN_QFIRST=0
                                    PROPER_RMAX_QAFTER=0 PROPER_RMIN_QAFTER=0
                                    SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA=${LEGACY_THETA:-1000000.0}) ;;
      norepair_inplace) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=1 PROPER_RMAX_QFIRST=0 PROPER_RMIN_QFIRST=0
                                    PROPER_RMAX_QAFTER=0 PROPER_RMIN_QAFTER=0) ;;
      sanity_theta10) letter=best; extra=(SGLANG_DAG_INPLACE_SHARE=0 PROPER_RMAX_QFIRST=0 PROPER_RMIN_QFIRST=0
                                    PROPER_RMAX_QAFTER=0 PROPER_RMIN_QAFTER=0 SGLANG_SPLICE_DEBUG_PLAIN_ROPE_THETA=10.0) ;;
    esac
    echo "$(date +%T) start $TAG $arm commit=$COMMIT ${extra[*]}"
    { echo "# model=$MODEL commit=$COMMIT dataset=$DATASET N=$N C=$C seed=$SEED env=${extra[*]}"
      (cd $DS && env SGLANG_EVAL_MODEL=$MODEL PROPER_QUESTION_FIRST=mixed PROPER_ORDER=shuffle \
          PROPER_GROUP=4 PROPER_SEED=$SEED SGLANG_EVAL_MEM_FRACTION=0.9 SGLANG_EVAL_TP=1 \
          SGLANG_DAG_VERSIONS=0 SGLANG_SPLICE_CONTENT_INDEX_ONLY=0 SGLANG_SPLICE_TREE_SIZE_DUMP=1 \
          SGLANG_SPLICE_DUMP_JSONL=$OUT/$arm.splice.jsonl SGLANG_EVAL_LOG_LEVEL=info \
          "${extra[@]}" $PY proper_concurrent_eval.py $letter $N $DATASET $C) ; } > $log 2>&1
    echo "$(date +%T) end $TAG $arm $(grep -c PILOT_RESULT $log)"
done
