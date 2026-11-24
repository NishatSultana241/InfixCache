# Source me. on_free_gpu CMD...: run CMD on the first GPU of $GPU_POOL (default
# "0 1") that no other on_free_gpu job holds (flock) and that has < 2000 MiB in
# use (other users' jobs), with CUDA_VISIBLE_DEVICES set to it. Blocks until one
# is free; returns CMD's exit code. Lets several queues share both GPUs without
# two jobs ever landing on the same one. Locks are released when CMD exits,
# also on a crash.
GPU_LOCK_DIR=${GPU_LOCK_DIR:-/workspace/InfixCache/benchmark/agentic/.gpu_locks}
mkdir -p $GPU_LOCK_DIR

on_free_gpu() {
    local g rc
    while true; do
        for g in ${GPU_POOL:-0 1}; do
            (
                flock -n 9 || exit 75
                [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] || exit 75
                echo "$(date '+%F %T') gpu$g: $*" >> $GPU_LOCK_DIR/history.log
                CUDA_VISIBLE_DEVICES=$g "$@"
            ) 9> $GPU_LOCK_DIR/gpu$g.lock
            rc=$?
            [ $rc -ne 75 ] && return $rc
        done
        sleep 30
    done
}
