# InfixCache image: the reference layout under /workspace that the experiment scripts expect.
#   docker build -t infixcache .
#   docker build -t infixcache --build-arg WITH_BASELINES=1 .   # + vLLM/LMCache and the scaled-RoPE env
#   docker run --gpus all -it -v /path/to/hf_cache:/workspace/hf_cache infixcache
# The EPIC baseline is not built here: its vLLM fork compiles against CUDA 12.3 (see the
# artifact README, section 2).
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates unzip build-essential \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain: python/ builds a PyO3 extension from rust/sglang-grpc (rust-toolchain.toml: 1.90)
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.90
ENV PATH=/root/.cargo/bin:$PATH \
    PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

# Miniforge (conda-forge only); the environment files' "defaults" channel is dropped below
RUN curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
        -o /tmp/mf.sh && bash /tmp/mf.sh -b -p /workspace/miniconda3 && rm /tmp/mf.sh
ENV PATH=/workspace/miniconda3/bin:$PATH

COPY benchmark/rag_divergence_pilot/DAG_SPLICE/artifact/envs /tmp/envs
RUN sed -i '/^  - defaults$/d' /tmp/envs/*.environment.yml \
    && conda env create -p /workspace/envs/sglang_orig -f /tmp/envs/sglang_orig.environment.yml \
    && conda clean -afy

COPY . /workspace/InfixCache
RUN PATH=/workspace/envs/sglang_orig/bin:$PATH \
    /workspace/envs/sglang_orig/bin/pip install --no-deps -e /workspace/InfixCache/python

ARG WITH_BASELINES=0
RUN if [ "$WITH_BASELINES" = 1 ]; then \
        conda env create -p /workspace/envs/lmcache_test -f /tmp/envs/lmcache_test.environment.yml && \
        conda env create -p /workspace/envs/sglang_infixcache -f /tmp/envs/sglang_infixcache.environment.yml && \
        PATH=/workspace/envs/sglang_infixcache/bin:$PATH \
        /workspace/envs/sglang_infixcache/bin/pip install --no-deps -e /workspace/InfixCache/python && \
        conda clean -afy; \
    fi

ENV HF_HOME=/workspace/hf_cache \
    CUDA_HOME=/usr/local/cuda-13.0 \
    PATH=/workspace/envs/sglang_orig/bin:/usr/local/cuda-13.0/bin:/workspace/miniconda3/bin:$PATH
RUN mkdir -p /workspace/hf_cache /workspace/models
WORKDIR /workspace/InfixCache
