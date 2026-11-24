#!/bin/bash
# Follow-up to run.sh: EPIC paper's own LegoLink settings, LegoLink-2 (its
# accuracy headline) and LegoLink-16 (its latency setting) = first k tokens of
# every paragraph (epic_bucketed_native_eval.py kvlinktok-k), EPIC_TIMING=1,
# same prompts, GPU 1. Waits for run.sh to finish, then rewrites summary.md.
HERE=$(cd "$(dirname "$0")" && pwd)
E5=$(cd "$HERE/../../experiment5" && pwd)
VDIR=$(cd "$E5/../../../vllm_with_lmcache" && pwd)
EPY=/workspace/envs/epic/bin/python
G=1
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
until grep -q REPAIR_TIMING_DONE $HERE/run.out 2>/dev/null; do sleep 30; done
for m in llama3 mistral; do
    for a in kvlinktok-2 kvlinktok-16; do
        log=$HERE/$m/epic_$a.log
        grep -q PILOT_RESULT $log 2>/dev/null && continue
        for try in 1 2; do
            until [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done
            echo "$(date +%T) start $m epic_$a try $try"
            (cd $VDIR && PATH=$(dirname $EPY):/usr/local/cuda-12.5/bin:$PATH CUDA_VISIBLE_DEVICES=$G \
                EPIC_TIMING=1 EPIC_GPU_UTIL=0.9 EPIC_PROMPTS=$E5/vllm_cmp/prompts_musique_$m.json \
                $EPY epic_bucketed_native_eval.py $a 128 musique 16) > $log 2>&1
            grep -q PILOT_RESULT $log && break
            sleep 60
        done
        echo "$(date +%T) end $m epic_$a $(grep -c PILOT_RESULT $log)"
    done
done
python3 $HERE/summarize.py $HERE > $HERE/summary.md
cat $HERE/summary.md
echo REPAIR_TIMING2_DONE
