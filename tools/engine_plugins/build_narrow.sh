#!/bin/sh
# Build the isolated YOLO26m K6-K9 + SPPF variant. Run at repository root.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 SELECTED_FAST_DIRECTORY NEW_DIRECTORY" >&2
    exit 2
fi
baseline=$1
out=$2
src=tools/engine_plugins
python=${PYTHON:-.venv-export/bin/python}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}
test -s "$baseline/optimized.onnx" && test -s "$baseline/fast.cache" || {
    echo "Missing optimized.onnx or fast.cache" >&2
    exit 1
}
mkdir "$out"
"$python" "$src/fuse_narrow.py" "$baseline/optimized.onnx" "$out/narrow.onnx"
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
    -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 \
    -isystem "$trt/include" -L"$trt/lib" "$src/qkv_pack.cu" "$src/stem.cu" \
    "$src/dw_silu.cu" "$src/sppf128.cu" "$src/narrow.cu" -lnvinfer -o "$out/libcombined.so"
"$python" docs/inference-deep-dive/experiments/yolo26m-engine-operators/build_variant.py \
    "$out/narrow.onnx" "$baseline/fast.cache" "$out/combined" \
    --plugin "$out/libcombined.so" --trtexec "$trt/bin/trtexec"
