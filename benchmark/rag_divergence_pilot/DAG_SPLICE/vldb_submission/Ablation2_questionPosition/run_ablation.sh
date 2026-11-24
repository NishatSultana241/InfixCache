#!/bin/bash
# Ablation 2: question-position-based recomputation (adaptive_repair.md
# section 23). Does knowing where the question sits beat other ways of
# spending the same repair budget?
#   models   Llama-3-8B-Instruct, Qwen2.5-32B-Instruct, Qwen2.5-14B-Instruct,
#            Qwen3-8B (thinking off), Mistral-7B-Instruct-v0.3
#   datasets one per task: musique (QA, F1), trec (classification, accuracy),
#            qmsum (query summarization, ROUGE-L), wmt16 (de->en translation, chrF)
#   workload proper_concurrent_eval.py, mixed layout (half the groups question
#            first, half after), shuffled, N=128 C=16 PROPER_GROUP=4, wave 2
#   seeds    0, 1, 2 (PROPER_SEED)
# Arms (SGLang, in-place sharing on for every splice arm):
#   full         arm a, 100% everywhere (upper bound)
#   norep        0% everywhere (lower bound)
#   best         arm best: 100% question-first, 0% question-after, client-sent position
#   best_detect  the same rule, position guessed by the engine (PROPER_SEND_QPOS=0)
#   fixed_eq     one share r on every chunk, r = this job's best recompute share
#   swap         reversed: 100% question-after, 0% question-first
#   random       full recompute for a random half of the requests, none for the rest
#   score        full recompute for the half whose prompt differs most from the
#                donor's (1 - Jaccard of token sets), none for the rest
# One job = (model, dataset, seed), its 8 arms in a row on one GPU; jobs
# alternate between GPU 0 and 1. Output <model>/<dataset>/s<seed>/<arm>/,
# table summary.md (mean and range over the seeds).
# Launch: setsid nohup bash run_ablation.sh > run_ablation.out 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../experiment5"
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
MODELS=${MODELS:-"meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-32B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3-8B mistralai/Mistral-7B-Instruct-v0.3"}
DATASETS=${DATASETS:-"musique trec qmsum wmt16"}
SEEDS=${SEEDS:-"0 1 2"}
ARMS=${ARMS:-"best full norep best_detect fixed_eq swap random score"}

arm() {  # arm <gpu> <model> <ds> <seed> <arm>
    local g=$1 model=$2 ds=$3 seed=$4 a=$5 letter=best extra=(SGLANG_DAG_INPLACE_SHARE=1)
    local out=$HERE/${model#*/}/$ds/s$seed/$a
    mkdir -p $out
    case $a in
      full)        letter=full; extra=() ;;
      norep)       extra+=(SGLANG_SPLICE_RMIN=0 SGLANG_SPLICE_RMAX=0) ;;
      best_detect) extra+=(PROPER_SEND_QPOS=0) ;;
      fixed_eq)    local r; r=$(python3 -c "import json,glob
for f in glob.glob('$HERE/${model#*/}/$ds/s$seed/best/*_gpu*.log'):
    for l in open(f):
        if l.startswith('PILOT_RESULT'): print(json.loads(l[13:])['wave2']['real_recompute_pct'] / 100)" | head -1)
                   [ -z "$r" ] && { echo "$(date +%T) skip $out (no best run)"; return; }
                   extra+=(SGLANG_SPLICE_RMIN=$r SGLANG_SPLICE_RMAX=$r) ;;
      swap)        extra+=(SGLANG_SPLICE_QPOS_RMIN_FIRST=0 SGLANG_SPLICE_QPOS_RMAX_FIRST=0
                           SGLANG_SPLICE_QPOS_RMIN_AFTER=1.0 SGLANG_SPLICE_QPOS_RMAX_AFTER=1.0) ;;
      random|score) extra+=(PROPER_REQ_SELECT=$a) ;;
    esac
    # done in an earlier launch (splice arms also need their splice dump: runs
    # before 2026-10-20 16:30 passed OUT as an absolute path, which
    # run_versions_compare.sh turns into $PWD/$OUT, so no dump was written)
    grep -q PILOT_RESULT $out/${letter}_gpu*.log 2>/dev/null \
        && { [ $a = full ] || [ -n "$(find $out -name '*_gpu*.jsonl' -size +0 2>/dev/null)" ]; } && return
    # Qwen2.5-32B full recompute (radix cache off) runs out of KV on qmsum at 0.9
    local mf=0.9; [[ $model == *32B* && $a == full ]] && mf=0.93
    for try in 1 2 3; do
        until [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done
        echo "$(date +%T) start ${model#*/} $ds s$seed $a gpu$g try $try"
        env PROPER_QUESTION_FIRST=mixed PROPER_GROUP=4 PROPER_SEED=$seed SCRIPT=proper_concurrent_eval.py \
            N=128 C=16 SGLANG_EVAL_MODEL=$model SGLANG_EVAL_MEM_FRACTION=$mf "${extra[@]}" \
            DATASET=$ds GPUS=$g ARMS=$letter OUT=$(realpath --relative-to=$PWD $out) \
            bash run_versions_compare.sh > $out/queue.out 2>&1
        grep -q PILOT_RESULT $out/${letter}_gpu$g.log 2>/dev/null && break
        sleep 60
    done
    echo "$(date +%T) end ${model#*/} $ds s$seed $a $(grep -c PILOT_RESULT $out/${letter}_gpu$g.log 2>/dev/null)"
}

# fetch any model not yet in HF_HOME (no-op for cached ones)
for m in $MODELS; do
    HF_HUB_OFFLINE=0 /workspace/envs/sglang_orig/bin/hf download $m > /dev/null 2>&1 \
        && echo "$(date +%T) model ready $m" || echo "$(date +%T) DOWNLOAD FAILED $m"
done
jobs=()
for seed in $SEEDS; do for ds in $DATASETS; do for m in $MODELS; do jobs+=("$m|$ds|$seed"); done; done; done
worker() {  # worker <gpu>: every other job
    local i=0
    for j in "${jobs[@]}"; do
        if [ $((i % 2)) = $1 ]; then
            IFS='|' read m ds seed <<< "$j"
            for a in $ARMS; do arm $1 $m $ds $seed $a; done
        fi
        i=$((i + 1))
    done
}
worker 0 & worker 1 &
wait

python3 - "$HERE" "$DATASETS" > $HERE/summary.md <<'EOF'
import glob, json, os, statistics as s, sys
H, DATASETS = sys.argv[1], sys.argv[2].split()
METRIC = {"musique": "F1", "hotpotqa": "F1", "2wikimultihopqa": "F1", "trec": "accuracy",
          "qmsum": "ROUGE-L", "wmt16": "chrF"}
arms = [("full", "full recompute (upper bound)"), ("norep", "no repair (lower bound)"),
        ("best", "arm best: position, client-sent"), ("best_detect", "arm best: position, engine-detected"),
        ("fixed_eq", "fixed share, equal cost"), ("swap", "position reversed"),
        ("random", "random half, equal cost"), ("score", "drift score (prompt Jaccard), equal cost")]
def load(model, ds, seed, arm):
    for f in glob.glob(f"{H}/{model}/{ds}/s{seed}/{arm}/*_gpu*.log"):
        for l in open(f):
            if l.startswith("PILOT_RESULT"):
                return json.loads(l[13:])
fmt = lambda v, k=3: "-" if not v else f"{s.mean(v):.{k}f}" + (f" ({min(v):.{k}f}-{max(v):.{k}f})" if len(v) > 1 else "")
print("# Ablation 2: question-position-based recomputation\n")
print("Mixed layout (half the requests with their own text -- question, query, text to classify or "
      "source sentence -- first, half after), shuffled, N=128 C=16, wave 2 (96 requests: 48 first + "
      "48 after), mean (min-max) over seeds. Recompute = share of reused tokens recomputed. qmsum: "
      "ROUGE-L hides damage (adaptive_repair.md 20a); judge it with experiment5_version_distance.py "
      "--llm-judge. Script: run_ablation.sh.\n")
for model in sorted(d for d in os.listdir(H) if os.path.isdir(f"{H}/{d}")):
    for ds in DATASETS:
        print(f"## {model}, {ds} ({METRIC.get(ds, 'F1')})\n")
        print("| Arm | seeds | all | question first | question after | recompute | TTFT s | E2E s |")
        print("|---|---|---|---|---|---|---|---|")
        for a, name in arms:
            runs = [d for d in (load(model, ds, sd, a) for sd in range(3)) if d]
            w = [[r for r in d["results"] if r["wave"] == 2] for d in runs]
            col = lambda pick: [s.mean(r["f1"] for r in x if pick(r)) for x in w]
            rc = [d["wave2"]["real_recompute_pct"] for d in runs if d["wave2"].get("real_recompute_pct") is not None]
            print(f"| {name} | {len(runs)} | {fmt(col(lambda r: True))} | {fmt(col(lambda r: r['question_first']))} | "
                  f"{fmt(col(lambda r: not r['question_first']))} | {fmt(rc, 1) if rc else '-'} | "
                  f"{fmt([s.mean(r['ttft_s'] for r in x) for x in w], 2)} | "
                  f"{fmt([s.mean(r['latency_s'] for r in x) for x in w], 2)} |")
        print()
EOF
echo ABLATION2_DONE
