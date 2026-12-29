#!/bin/sh
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
work=${TMPDIR:-/tmp}/jaide-cuda-check
cu=${CUDA_HEADERS:-$work/sdk}

echo "cuda header cache: $cu"
if [ ! -d "$cu/nvidia/cuda_runtime/include" ]; then
    python3 -m pip install --quiet --target "$cu" \
        nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cuda-cccl-cu12
fi

mkdir -p "$work"
cat > "$work/stub.h" <<'EOF'
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
static uint3 threadIdx;
static uint3 blockIdx;
static uint3 blockDim;
static uint3 gridDim;
template <typename T> inline T atomicAdd(T *address, T value) { *address += value; return *address; }
template <typename T> inline T atomicCAS(T *address, T compare, T value) { T old = *address; if (old == compare) *address = value; return old; }
inline void __syncthreads() {}
inline float __expf(float x) { return expf(x); }
inline float __logf(float x) { return logf(x); }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
#define cudaMemcpyToSymbol(a, b, c) ((void)0)
EOF

python3 - "$root" "$work" <<'PY'
import re
import sys

root, work = sys.argv[1], sys.argv[2]
for name in ("kernels", "engine"):
    source = open(f"{root}/src/unified/cuda/{name}.cu").read()
    source = re.sub(r"<<<[^<>]*>>>", "", source)
    source = source.replace("#include <cuda_runtime.h>", "")
    open(f"{work}/{name}.cpp", "w").write(source)
PY

inc="-I$cu/nvidia/cuda_nvcc/include -I$cu/nvidia/cuda_runtime/include -I$cu/nvidia/cublas/include"
inc="$inc -I$cu/nvidia/cuda_cccl/include -I$root/src/unified/cuda"

status=0
for source in kernels engine; do
    echo "checking $source.cu"
    if g++ -std=c++17 -fsyntax-only -w -include "$work/stub.h" $inc "$work/$source.cpp"; then
        echo "$source.cu clean"
    else
        status=1
    fi
done

exit $status
