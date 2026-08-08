#!/bin/bash
# Build flash-attn 2.8.3 from source for Blackwell sm_120, against agent env's torch.
# Toolchain (nvcc + gcc12) comes from the ISOLATED fa-build env; the only thing that
# lands in the agent env is the compiled flash_attn package.
set -uo pipefail

FA="$HOME/miniconda3/envs/fa-build"
AGENT="$HOME/miniconda3/envs/agent"
SRC="$(cd "$(dirname "$0")/../logs/flash-attention-src" && pwd)"

export CUDA_HOME="$FA"
export PATH="$FA/bin:$PATH"
export CC="$FA/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$FA/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS="${MAX_JOBS:-32}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
# conda CUDA layout: real headers live under targets/.../include, libs under lib (not lib64).
# torch cpp_extension only adds $CUDA_HOME/include and $CUDA_HOME/lib64, so the host g++
# compile of torch's CUDAStream.h fails to find cuda_runtime_api.h and the linker misses
# libcudart. Supplement both via CPATH / LIBRARY_PATH.
export CPATH="$FA/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$FA/lib:$FA/targets/x86_64-linux/lib:$FA/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
# Do NOT put $FA/lib ahead of agent libs at build link time beyond what's needed.

echo "=== build env ==="
echo "CUDA_HOME=$CUDA_HOME"
echo "CXX=$CXX"
"$FA/bin/nvcc" --version | tail -1
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST  MAX_JOBS=$MAX_JOBS"
echo "torch: $("$AGENT/bin/python" -c 'import torch;print(torch.__version__)')"
echo "src: $SRC"
echo "=== starting build $(date -Iseconds) ==="

cd "$SRC"
"$AGENT/bin/pip" install . --no-build-isolation --no-deps -v
rc=$?
echo "=== build finished rc=$rc $(date -Iseconds) ==="
exit $rc
