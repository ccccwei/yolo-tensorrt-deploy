#!/bin/sh
set -eu
output=${1:?Usage: build.sh OUTPUT_BINARY}
src_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
trt_root=${TensorRT_ROOT:-/usr/local/TensorRT}
cuda_root=${CUDA_PATH:-/usr/local/cuda-11.8}
if pkg-config --exists opencv; then opencv=opencv; else opencv=opencv4; fi
mkdir -p "$(dirname -- "$output")"
# pkg-config expands into separate compile/link flags for the installed OpenCV.
${CXX:-c++} -std=c++17 -O2 "$src_dir/dump_outputs.cpp" -o "$output" \
  -isystem "$trt_root/include" -isystem "$cuda_root/include" $(pkg-config --cflags "$opencv") \
  -L"$trt_root/lib" -L"$cuda_root/lib64" -Wl,-rpath,"$trt_root/lib:$cuda_root/lib64" \
  -lnvinfer -lcudart -ldl $(pkg-config --libs-only-L "$opencv") -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
