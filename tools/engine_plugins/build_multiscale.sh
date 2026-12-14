#!/bin/sh
# Run at the repository root. All stages use the same plugin library.
set -eu
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "Usage: $0 NARROW_ONNX TIMING_CACHE NEW_DIRECTORY [branches|conv|fused]" >&2
    exit 2
fi
out=$3
stage=${4:-fused}
src=tools/engine_plugins
python=${PYTHON:-.venv-export/bin/python}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}
test -s "$1" && test -s "$2" || { echo "Missing graph or timing cache" >&2; exit 1; }
mkdir "$out"
"$python" "$src/fuse_multiscale.py" "$1" "$out/multiscale.onnx" --stage "$stage"
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
    -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 -DYOLO_NARROW_TUNED \
    -isystem "$trt/include" -L"$trt/lib" "$src/projections/plugins.cu" \
    "$src/projections/front.cu" "$src/projections/mid.cu" "$src/projections/softmax400.cu" \
    "$src/dw_silu.cu" "$src/narrow.cu" "$src/qkv_pack.cu" "$src/sppf128.cu" \
    "$src/stem.cu" "$src/projections/stride2.cu" -lnvinfer -o "$out/libmultiscale.so"
"$python" docs/inference-deep-dive/experiments/yolo26m-engine-operators/build_variant.py \
    "$out/multiscale.onnx" "$2" "$out/optimized" \
    --plugin "$out/libmultiscale.so" --trtexec "$trt/bin/trtexec"
