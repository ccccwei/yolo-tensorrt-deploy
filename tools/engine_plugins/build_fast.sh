#!/bin/sh
# Run from the repository root with the matching TensorRT 8.6 timing cache.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 YOLO26M.onnx SEED.cache NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
model=$1
seed=$2
out=$3
plugins=tools/engine_plugins
python=${PYTHON:-.venv-export/bin/python}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}
test -s "$model" && test -s "$seed" || { echo "Model or timing cache missing" >&2; exit 1; }
mkdir "$out"
work=$(mktemp -d "$out/graphs.XXXXXXXX")
trap 'rm -rf "$work"' EXIT

"$python" tools/grouped_topk.py "$model" "$work/grouped.onnx" --groups 8
"$python" "$plugins/defer_head_sigmoid.py" "$work/grouped.onnx" "$work/deferred.onnx"
"$python" "$plugins/fold_split_concat.py" "$work/deferred.onnx" "$work/folded.onnx"
"$python" "$plugins/fuse_qkv_pack.py" "$work/folded.onnx" "$work/attention.onnx"
"$python" "$plugins/widen_c3k.py" "$work/attention.onnx" "$work/wide.onnx" --layers 2 4 6 8 13 16 19
"$python" "$plugins/fuse_stem.py" "$work/wide.onnx" "$work/stem.onnx"
"$python" "$plugins/fuse_dw_silu.py" "$work/stem.onnx" "$work/dw.onnx"
"$python" "$plugins/fuse_sppf.py" "$work/dw.onnx" "$out/optimized.onnx"

nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared \
    -Xcompiler=-fPIC -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 \
    -isystem "$trt/include" -L"$trt/lib" "$plugins/qkv_pack.cu" "$plugins/stem.cu" \
    "$plugins/dw_silu.cu" "$plugins/sppf.cu" -lnvinfer -o "$out/libyolo.so"
"$python" docs/inference-deep-dive/experiments/yolo26m-engine-operators/build_variant.py \
    "$out/optimized.onnx" "$seed" "$out/fast" --plugin "$out/libyolo.so" --trtexec "$trt/bin/trtexec"
