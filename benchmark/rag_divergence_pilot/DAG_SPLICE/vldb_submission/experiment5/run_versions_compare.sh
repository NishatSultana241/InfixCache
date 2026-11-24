#!/bin/bash
# Old (arm D) vs new (arm D + SGLANG_DAG_VERSIONS: several cached versions per
# document, closest-context pick, recompute+store when too far) under load:
# concurrent_eval_NEW.py, Qwen2.5-14B, qasper n=32, concurrency 16. Each arm
# runs once per GPU, in opposite order. chash = experiment 1's content-hash
# control (SGLANG_SPLICE_CONTENT_INDEX_ONLY=1). Launch detached:
#   setsid nohup bash run_versions_compare.sh > versions/compare.out 2>&1 < /dev/null &
cd "$(dirname "$0")"
E=${E:-/workspace/envs/sglang_orig}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$E/bin:$CUDA_HOME/bin:$PATH CUDA_HOME
export SGLANG_EVAL_MODEL=${SGLANG_EVAL_MODEL:-Qwen/Qwen2.5-14B-Instruct}
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export SGLANG_SPLICE_TREE_SIZE_DUMP=1
# SCRIPT=concurrent_eval.py: experiment 1's workload (documents ingested before
# the timed batch); default concurrent_eval_NEW.py (all requests live)
SCRIPT=${SCRIPT:-concurrent_eval_NEW.py}; OUT=${OUT:-versions}
mkdir -p $OUT
N=${N:-32}; C=${C:-16}

one() {  # one <gpu> <old|new|chash|head>
    local dump=$PWD/$OUT/$2_gpu$1.jsonl
    rm -f "$dump"
    local v=0 ci=0 extra=(); [ "$2" = new ] && v=1; [ "$2" = chash ] && ci=1
    # head = plain arm D + head-probe budget r(h) up to SGLANG_SPLICE_RMAX
    # (benchmark_eval.py default 0.30); see head-probe notes in experiment5
    [ "$2" = head ] && extra=(SGLANG_SPLICE_HEAD_PROBE=1 SGLANG_SPLICE_INTERIOR_REPAIR=1
                              SGLANG_SPLICE_GAP_FOLD_ENABLE=1)
    # interior = the head arm without the probe (isolates the repair path)
    [ "$2" = interior ] && extra=(SGLANG_SPLICE_INTERIOR_REPAIR=1 SGLANG_SPLICE_GAP_FOLD_ENABLE=1)
    # *_ip: the same, with the repair's KEEP runs shared in place, not copied
    [ "$2" = interior_ip ] && extra=(SGLANG_SPLICE_INTERIOR_REPAIR=1 SGLANG_SPLICE_GAP_FOLD_ENABLE=1
                                     SGLANG_SPLICE_GAP_INPLACE=1)
    [ "$2" = head_ip ] && extra=(SGLANG_SPLICE_HEAD_PROBE=1 SGLANG_SPLICE_INTERIOR_REPAIR=1
                                 SGLANG_SPLICE_GAP_FOLD_ENABLE=1 SGLANG_SPLICE_GAP_INPLACE=1)
    # *_nc: also no prefill cut at each reuse span; spans become same-round gaps
    nc=(SGLANG_SPLICE_NO_REUSE_CAP=1 SGLANG_SPLICE_MAX_GAPS_PER_ROUND=8)
    [ "$2" = interior_nc ] && extra=(SGLANG_SPLICE_INTERIOR_REPAIR=1 SGLANG_SPLICE_GAP_FOLD_ENABLE=1
                                     SGLANG_SPLICE_GAP_INPLACE=1 "${nc[@]}")
    [ "$2" = head_nc ] && extra=(SGLANG_SPLICE_HEAD_PROBE=1 SGLANG_SPLICE_INTERIOR_REPAIR=1
                                 SGLANG_SPLICE_GAP_FOLD_ENABLE=1 SGLANG_SPLICE_GAP_INPLACE=1 "${nc[@]}")
    # *_hang: also hang borrowed runs into the request's tree path (tree_v2.cpp
    # SGLANG_DAG_HANG_BORROWED), so later walks follow the whole document
    [ "$2" = interior_hang ] && extra=(SGLANG_SPLICE_INTERIOR_REPAIR=1 SGLANG_SPLICE_GAP_FOLD_ENABLE=1
                                       SGLANG_SPLICE_GAP_INPLACE=1 "${nc[@]}" SGLANG_DAG_HANG_BORROWED=1)
    [ "$2" = head_hang ] && extra=(SGLANG_SPLICE_HEAD_PROBE=1 SGLANG_SPLICE_INTERIOR_REPAIR=1
                                   SGLANG_SPLICE_GAP_FOLD_ENABLE=1 SGLANG_SPLICE_GAP_INPLACE=1 "${nc[@]}"
                                   SGLANG_DAG_HANG_BORROWED=1)
    # headbest: arm D's own end-trim, budget from the head probe (no interior
    # repair); the best probe configuration so far (2026-10-07)
    [ "$2" = headbest ] && extra=(SGLANG_SPLICE_HEAD_PROBE=1 SGLANG_DAG_HANG_BORROWED=1
                                  SGLANG_SPLICE_PROBE_SAME_ROUND=1)
    # front*: arm D with front repair (recompute the document's opening band,
    # reuse the rest as a gap); _ip shares that gap in place, _hang also keeps
    # the whole document walkable (tree_v2.cpp)
    # jaccard: arm D, end-trim budget from context token overlap,
    # d = 1 - Jaccard(donor ancestors, request prefix) (dag_splice.ctx_jaccard)
    [ "$2" = jaccard ] && extra=(SGLANG_SPLICE_CTX_JACCARD=1)
    # jaccard_all: the same, but every spliced span is scored and every scored
    # span gets some repair (dag_splice.SGLANG_SPLICE_REPAIR_EVERY_SPLICE)
    [ "$2" = jaccard_all ] && extra=(SGLANG_SPLICE_CTX_JACCARD=1 SGLANG_SPLICE_REPAIR_EVERY_SPLICE=1)
    # jaccard_all_pf: jaccard_all with profile-placed repair, front band included
    [ "$2" = jaccard_all_pf ] && extra=(SGLANG_SPLICE_CTX_JACCARD=1 SGLANG_SPLICE_REPAIR_EVERY_SPLICE=1
                                        SGLANG_SPLICE_PROFILE_SELECT=1 SGLANG_SPLICE_FRONT_REPAIR=1)
    # jaccard_all_pf_ip: the same, with the reused middle after the front
    # repair borrowing the donor's slots instead of copying them -- the copies
    # filled the pool and evicted later requests' documents on qasper/triviaqa
    [ "$2" = jaccard_all_pf_ip ] && extra=(SGLANG_SPLICE_CTX_JACCARD=1 SGLANG_SPLICE_REPAIR_EVERY_SPLICE=1
                                           SGLANG_SPLICE_PROFILE_SELECT=1 SGLANG_SPLICE_FRONT_REPAIR=1
                                           SGLANG_SPLICE_GAP_INPLACE=1)
    # full: arm A, every prompt fully recomputed -- the reference answers
    # base: arm E, stock SGLang radix cache, no splicing
    # dag_new: DAG_NEW (benchmark_eval.py arm n) -- DAG reuse, no partial repair,
    # confidence-gated full recompute of the least confident 15% (SGLANG_EVAL_GATE_FRAC)
    local letter=d; [ "$2" = full ] && letter=a; [ "$2" = base ] && letter=e
    [ "$2" = dag_new ] && letter=n
    # best: benchmark_eval.py arm best (= jaccard_all_pf_ip, flags set there)
    [ "$2" = best ] && letter=best
    # best_chash: arm best with content-hash matching instead of the DAG
    [ "$2" = best_chash ] && letter=best && ci=1
    [ "$2" = front ] && extra=(SGLANG_SPLICE_FRONT_REPAIR=1)
    [ "$2" = front_ip ] && extra=(SGLANG_SPLICE_FRONT_REPAIR=1 SGLANG_SPLICE_GAP_INPLACE=1)
    [ "$2" = front_hang ] && extra=(SGLANG_SPLICE_FRONT_REPAIR=1 SGLANG_SPLICE_GAP_INPLACE=1
                                    SGLANG_DAG_HANG_BORROWED=1)
    (cd ../.. && env CUDA_VISIBLE_DEVICES=$1 SGLANG_DAG_VERSIONS=$v SGLANG_SPLICE_CONTENT_INDEX_ONLY=$ci \
        "${extra[@]}" \
        SGLANG_SPLICE_DUMP_JSONL=$dump \
        $E/bin/python $SCRIPT $letter $N ${DATASET:-qasper} $C) > $OUT/$2_gpu$1.log 2>&1
    echo "$2 gpu=$1 exit $?"
}
if [ -n "$ARMS" ]; then  # e.g. ARMS=chash: just these arms, once per GPU
    # GPUS="1": run each arm on just these GPUs (default both)
    for a in $ARMS; do for g in ${GPUS:-0 1}; do one $g $a & done; wait; done
else
    ( one 0 old; one 0 new ) &
    ( one 1 new; one 1 old ) &
fi
wait
echo DONE
