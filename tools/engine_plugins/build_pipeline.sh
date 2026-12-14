#!/bin/sh
# The source directory contains the previous (multiscale) graph and timing cache.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 MULTISCALE_DIR NEW_DIRECTORY [tiles|exits|separate|joined|final|joins]" >&2
    exit 2
fi
base=$1
out=$2
stage=${3:-joins}
graph=$stage
src=tools/engine_plugins
pr=$src/projections
python=${PYTHON:-.venv-export/bin/python}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}
test -s "$base/optimized.onnx" && test -s "$base/optimized.cache" || {
    echo "Missing multiscale optimized.onnx or optimized.cache" >&2
    exit 1
}
case "$stage" in
    tiles)
        test -s "$base/optimized.engine" && test -s "$base/optimized.layers.json" || {
            echo "The tiles control needs the previous plan and layer map" >&2
            exit 1
        }
        set -- ;;
    exits) set -- "$pr/exit160.cu" ;;
    separate|joined|final|joins)
        set -- -DYOLO_TUNE_PYRAMID "$pr/exit160.cu" "$pr/attention.cu" "$pr/wide.cu"
        if [ "$stage" = joins ]; then
            graph=final
            set -- -DYOLO_TUNE_JOINS "$@"
        fi ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
mkdir "$out"
if [ "$stage" = tiles ]; then
    # Isolate kernel selection from graph construction and tactic selection.
    for ext in engine layers.json onnx cache; do
        cp "$base/optimized.$ext" "$out/"
    done
else
    "$python" "$src/fuse_pipeline.py" "$base/optimized.onnx" "$out/pipeline.onnx" --stage "$graph"
fi
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
    -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 -DYOLO_NARROW_TUNED -DYOLO_TUNE_EXITS \
    -isystem "$trt/include" -L"$trt/lib" "$pr/plugins.cu" "$pr/front.cu" "$pr/mid.cu" \
    "$pr/softmax400.cu" "$src/dw_silu.cu" "$src/narrow.cu" "$src/qkv_pack.cu" "$src/sppf128.cu" \
    "$src/stem.cu" "$pr/stride2.cu" "$@" -lnvinfer -o "$out/libpipeline.so"
if [ "$stage" != tiles ]; then
    "$python" docs/inference-deep-dive/experiments/yolo26m-engine-operators/build_variant.py \
        "$out/pipeline.onnx" "$base/optimized.cache" "$out/optimized" \
        --plugin "$out/libpipeline.so" --trtexec "$trt/bin/trtexec"
    mv "$out/pipeline.onnx" "$out/optimized.onnx"
fi
(cd "$out" && sha256sum optimized.engine libpipeline.so optimized.onnx optimized.cache optimized.layers.json > SHA256SUMS)
