# GPU Memory Types
GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
GPU_MEMORY_TYPE_WEIGHTS = "weights"
GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"

GPU_MEMORY_ALL_TYPES = [
    GPU_MEMORY_TYPE_KV_CACHE,
    GPU_MEMORY_TYPE_WEIGHTS,
    GPU_MEMORY_TYPE_CUDA_GRAPH,
]

HEALTH_CHECK_RID_PREFIX = "HEALTH_CHECK"
# background document-version builds (mem_cache/dag_splice.py)
VERSION_BUILD_RID_PREFIX = "DAGVER-"
# requests computed with no cache reuse at all (confidence-gated full
# recompute, benchmark concurrent_eval.py SGLANG_EVAL_GATE)
NO_REUSE_RID_PREFIX = "NORECOMP-"
