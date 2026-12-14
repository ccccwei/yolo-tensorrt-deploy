#!/bin/sh
set -eu
output=${1:?Usage: build.sh OUTPUT_BINARY}
src_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cuda_root=${CUDA_PATH:-/usr/local/cuda-11.8}
trt_root=${TensorRT_ROOT:-/usr/local/TensorRT}
cupti_root=${CUPTI_ROOT:-"$cuda_root/extras/CUPTI"}
mkdir -p "$(dirname -- "$output")"
${CXX:-c++} -std=c++17 -O2 -Wall -Wextra "$src_dir/kernel_trace.cpp" -o "$output" \
  -isystem "$cuda_root/include" -isystem "$cupti_root/include" -isystem "$trt_root/include" \
  -L"$cuda_root/lib64" -L"$cupti_root/lib64" -L"$trt_root/lib" \
  -Wl,-rpath,"$cuda_root/lib64:$cupti_root/lib64:$trt_root/lib" -lcupti -lcudart -lnvinfer -ldl -pthread
