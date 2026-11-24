#!/bin/bash
# Live serving under Poisson arrivals, question-after stable prompts
# (adaptive_repair.md section 34): replaces the old Q3 runs (old design and
# datasets). Per model, one server per arm on $GPU, then for each dataset and
# request rate one sglang.bench_serving run of all 384 prompts (seeds 0-2 of
# ../after_stable/prompts, export_prompts.py), cache flushed before each run so
# a replayed prompt never hits its own earlier copy.
#   arms     best (InfixCache, the evaluation's flags via serve_sglang.py),
#            e (SGLang radix), vllm_pc (vLLM 0.25.1 prefix caching, block 16,
#            KV pool = SGLang's, as in ../run_eval.sh)
#   rates    2 4 8 16 req/s; output length = the evaluation's max_new_tokens
#            (ignore_eos, bench_serving's default), max concurrency 64
# Output: <model>/<arm>_<dataset>_r<rate>.jsonl (bench_serving's metrics),
# server logs <model>/<arm>_server.log. Finished runs are skipped on relaunch.
# Launch: setsid nohup bash run_serving.sh > run_serving.out 2>&1 < /dev/null &
HERE=$(cd "$(dirname "$0")" && pwd)
SG=/workspace/envs/sglang_orig/bin
VPY=/workspace/envs/lmcache_test/bin/python
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1
export PATH=$SG:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
GPU=${GPU:-0}
PORT=${PORT:-31000}
MODELS=${MODELS:-"meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen3-8B Qwen/Qwen2.5-32B-Instruct"}
ARMS=${ARMS:-"best e vllm_pc"}
DATASETS=${DATASETS:-"musique qmsum"}
RATES=${RATES:-"2 4 8 16"}
declare -A POOL=([Meta-Llama-3-8B-Instruct]=457840 [Qwen3-8B]=404764 [Qwen2.5-32B-Instruct]=40216)

wait_gpu() { until [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 30; done; }

start_server() {  # start_server <arm> <model> <log>
    local arm=$1 model=$2 log=$3 name=${2#*/}
    if [ $arm = vllm_pc ]; then
        CUDA_VISIBLE_DEVICES=$GPU VLLM_SERVER_DEV_MODE=1 PATH=$(dirname $VPY):$PATH setsid $VPY \
            -m vllm.entrypoints.openai.api_server --model $model --port $PORT \
            --gpu-memory-utilization 0.9 --block-size 16 --enable-prefix-caching \
            --max-num-batched-tokens 8192 --num-gpu-blocks-override $(( (POOL[$name] + 15) / 16 )) \
            > $log 2>&1 < /dev/null &
    else
        CUDA_VISIBLE_DEVICES=$GPU setsid $SG/python $HERE/serve_sglang.py $arm $model $PORT \
            $HERE/$name/${arm}_splice_dump.jsonl > $log 2>&1 < /dev/null &
    fi
    SERVER_PID=$!
    for i in $(seq 1 120); do  # up to 20 min (32B load)
        curl -sf localhost:$PORT/health > /dev/null 2>&1 && return 0
        kill -0 $SERVER_PID 2>/dev/null || return 1
        sleep 10
    done
    return 1
}

stop_server() {
    kill -- -$SERVER_PID 2>/dev/null; sleep 5; kill -9 -- -$SERVER_PID 2>/dev/null
    until [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 5; done
}

for model in $MODELS; do
    name=${model#*/}; mkdir -p $HERE/$name
    for arm in $ARMS; do
        todo=0
        for ds in $DATASETS; do for r in $RATES; do
            [ -s $HERE/$name/${arm}_${ds}_r$r.jsonl ] || todo=1
        done; done
        [ $todo = 0 ] && continue
        wait_gpu
        echo "$(date +%T) start server $name $arm gpu$GPU"
        if ! start_server $arm $model $HERE/$name/${arm}_server.log; then
            echo "$(date +%T) SERVER FAILED $name $arm (see ${arm}_server.log)"; stop_server; continue
        fi
        backend=sglang; [ $arm = vllm_pc ] && backend=vllm
        for ds in $DATASETS; do
            f=$HERE/prompts/${name}_${ds}.jsonl; L=$(cat $HERE/prompts/${name}_${ds}.outlen)
            for r in $RATES; do
                out=$HERE/$name/${arm}_${ds}_r$r.jsonl
                [ -s $out ] && continue
                if [ $arm = vllm_pc ]; then curl -s -X POST localhost:$PORT/reset_prefix_cache > /dev/null; flush=(); else flush=(--flush-cache); fi
                echo "$(date +%T) run $name $arm $ds rate $r"
                $SG/python -m sglang.bench_serving --backend $backend --host 127.0.0.1 --port $PORT \
                    --model $model --dataset-name custom --dataset-path $f --num-prompts 384 \
                    --request-rate $r --sharegpt-output-len $L --max-concurrency 64 "${flush[@]}" \
                    --output-file $out > $HERE/$name/${arm}_${ds}_r$r.out 2>&1
                [ -s $out ] && echo "$(date +%T) done $name $arm $ds rate $r" \
                            || echo "$(date +%T) RUN FAILED $name $arm $ds rate $r (see .out)"
            done
        done
        stop_server
    done
done
echo SERVING_DONE
