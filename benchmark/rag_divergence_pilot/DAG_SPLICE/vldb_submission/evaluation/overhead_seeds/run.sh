#!/bin/bash
# Per-request CPU time (lookup, insert, splice planning; SGLANG_SPLICE_TIMING)
# and cache size / host RSS (SGLANG_CACHE_SIZE_LOG) under serving, on the
# two-turn workload of ../followup_cmp, seeds 0/4/7 (others exceed 8k tokens).
# Arms: best (InfixCache, current defaults), best_old (HANG_BORROWED=0
# CHAIN_TRIE=0), best_chash (content hash), base (stock radix tree).
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 SGLANG_CACHE_SIZE_LOG=1 \
       SGLANG_SPLICE_TIMING=1 SGLANG_SPLICE_TIMING_EVERY=2
export PROPER_QUESTION_FIRST=0 PROPER_ORDER=stable PROPER_GROUP=6 PROPER_OWN_DISTRACTORS=2 \
       PROPER_LB_MIN_CHARS=0 PROPER_LB_MAX_CHARS=30000 PROPER_FOLLOWUP=1 PROPER_FOLLOWUP_ANSWER=gold
run() {  # run <gpu> <seed> <name> <arm> <env...>
    local g=$1 s=$2 n=$3 a=$4; shift 4
    local out=$HERE/s$s/$n; mkdir -p $out
    grep -q PILOT_RESULT $out/*.log 2>/dev/null && return
    for try in 1 2; do
        until [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 20; done
        echo "$(date +%T) start s$s $n try $try"
        (cd $E5 && env PROPER_SEED=$s SCRIPT=proper_concurrent_eval.py N=132 C=16 \
            SGLANG_EVAL_MODEL=meta-llama/Meta-Llama-3-8B-Instruct SGLANG_EVAL_MEM_FRACTION=0.9 "$@" \
            DATASET=lb_2wikimqa GPUS=$g ARMS=$a OUT=$(realpath --relative-to=$E5 $out) \
            bash run_versions_compare.sh > /dev/null 2>&1)
        grep -q PILOT_RESULT $out/*.log 2>/dev/null && break
    done
    echo "$(date +%T) end s$s $n $(grep -c PILOT_RESULT $out/*.log 2>/dev/null)"
}
arm() {  # arm <gpu> <seed> <name>
    case $3 in
      best)       run $1 $2 best best SGLANG_DAG_INPLACE_SHARE=1 ;;
      best_old)   run $1 $2 best_old best SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0 ;;
      best_chash) run $1 $2 best_chash best_chash SGLANG_DAG_INPLACE_SHARE=1 SGLANG_DAG_HANG_BORROWED=0 SGLANG_SPLICE_CHAIN_TRIE=0 ;;
      base)       run $1 $2 base base ;;
    esac
}
jobs=(); for s in 0 4 7; do for a in best best_chash best_old base; do jobs+=("$s $a"); done; done
worker() { local i=0; for j in "${jobs[@]}"; do [ $((i++ % 2)) = $1 ] && arm $1 $j; done; }
worker 0 & worker 1 & wait
python3 - "$HERE" > $HERE/summary.md <<'PY'
import glob, json, re, statistics as st, sys
H = sys.argv[1]
names = [("best", "InfixCache (arm best)"), ("best_old", "InfixCache, no hang-borrowed"),
         ("best_chash", "Content hash"), ("base", "Stock radix tree")]
print("Two-turn LongBench 2wikimqa, Llama-3-8B, N=132 C=16, mean over seeds 0/4/7 (min-max in brackets).\n")
print("| Arm | Lookup ms/req | Insert ms/req | Splice plan ms/req | Total ms/req | Peak cached tokens | Peak host RSS MB | Turn 1 TTFT s | Turn 2 TTFT s | Turn 1 F1 | Turn 2 F1 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for n, name in names:
    rows = []
    for s in (0, 4, 7):
        fs = glob.glob(f"{H}/s{s}/{n}/*.log")
        if not fs: continue
        last = res = None; c = r = 0
        for l in open(fs[0], errors="ignore"):
            if l.startswith("[SPLICE-TIMING]"): last = l
            m = re.search(r"\[CACHE-SIZE\] cached=(-?\d+) kv_used=\d+ pool=\d+ rss_mb=(\d+)", l)
            if m: c, r = max(c, int(m[1])), max(r, int(m[2]))
            if l.startswith("PILOT_RESULT"): res = json.loads(l[13:])
        if not res or not last: continue
        t = {k: float(v) for k, v in re.findall(r"(\S+)=([\d.]+)/\d+", last)}
        k = 1000 / res["n"]
        look = t.get("cache.match_prefix", 0) * k
        ins = (t.get("cache.insert_finished", 0) + t.get("cache.insert_unfinished", 0)) * k
        spl = sum(v for kk, v in t.items() if kk.startswith("splice.")) * k
        rows.append((look, ins, spl, look + ins + spl, c, r, res["wave2"]["avg_ttft_s"],
                     res["wave3"]["avg_ttft_s"], res["wave2"]["avg_f1"], res["wave3"]["avg_f1"]))
    if not rows:
        print(f"| {name} | missing |"); continue
    f = lambda i, fmt: f"{fmt.format(st.mean(x[i] for x in rows))} [{fmt.format(min(x[i] for x in rows))}-{fmt.format(max(x[i] for x in rows))}]"
    print(f"| {name} ({len(rows)} seeds) | {f(0,'{:.1f}')} | {f(1,'{:.1f}')} | {f(2,'{:.1f}')} | {f(3,'{:.1f}')} "
          f"| {st.mean(x[4] for x in rows)/1000:.0f}k | {st.mean(x[5] for x in rows):.0f} | {f(6,'{:.2f}')} | {f(7,'{:.2f}')} "
          f"| {st.mean(x[8] for x in rows):.3f} | {st.mean(x[9] for x in rows):.3f} |")
PY
echo OVERHEAD_DONE
