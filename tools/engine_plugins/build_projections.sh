#!/bin/sh
# Static SM86, batch 1, YOLO26m. Use an empty destination for each experiment.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 NARROW_ONNX TIMING_CACHE NEW_DIRECTORY" >&2
    exit 2
fi
out=$3
src=tools/engine_plugins
python=${PYTHON:-.venv-export/bin/python}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}
test -s "$1" && test -s "$2" || { echo "Missing graph or timing cache" >&2; exit 1; }
mkdir "$out"
"$python" "$src/fuse_projections.py" "$1" "$out/projections.onnx" \
    --layers 2 13 25 --split13 --inner --front --neck --tail
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
    -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 -DYOLO_NARROW_TUNED \
    -isystem "$trt/include" -L"$trt/lib" "$src/qkv_pack.cu" "$src/stem.cu" \
    "$src/dw_silu.cu" "$src/sppf128.cu" "$src/narrow.cu" \
    "$src/projections/plugins.cu" "$src/projections/stride2.cu" -lnvinfer -o "$out/libprojections.so"
"$python" docs/inference-deep-dive/experiments/yolo26m-engine-operators/build_variant.py \
    "$out/projections.onnx" "$2" "$out/optimized" \
    --plugin "$out/libprojections.so" --trtexec "$trt/bin/trtexec"
