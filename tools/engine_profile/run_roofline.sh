#!/bin/sh
# Run from the repository root. No clock, driver or permission changes.
set -eu
if [ "$#" != 1 ]; then
    echo "Usage: $0 NEW_DIRECTORY" >&2
    exit 2
fi
out=$1
tools=tools/engine_profile
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
model=${MODEL_DIR:-artifacts/yolo26m-sub3/selected}
previous=${PREVIOUS_DIR:-artifacts/yolo26m-graph-round2}
inputs=${INPUT_DIR:-artifacts/grouped-topk-IAqxawtr/inputs}
trt=${TensorRT_ROOT:-/usr/local/TensorRT}/bin/trtexec
engine=$model/fast.engine
plugin=$model/libyolo.so
for f in "$engine" "$plugin" "$model/fast.layers.json" "$previous/trt-pack.engine" "$previous/libqkv.so" \
         "$inputs/bus.bin" "$inputs/zidane.bin" "$trt"; do
    test -s "$f" || { echo "Missing: $f" >&2; exit 1; }
done
mkdir "$out"
cp "$model/fast.layers.json" "$out/fast.layers.json"
sha256sum "$engine" "$plugin" "$model/fast.layers.json" "$inputs/bus.bin" "$inputs/zidane.bin" > "$out/sha256.txt"
sh "$tools/build.sh" "$out/kernel_trace"
nvcc -std=c++17 -O2 "$tools/occupancy.cu" -o "$out/occupancy"
nvcc -std=c++17 -O3 -arch=sm_86 "$tools/calibrate.cu" -lcublas -o "$out/calibrate"

paired_compute() {
    label=$1
    ref=$2
    lib=$3
    folder=$4
    shift 4
    python3 "$exp/bench.py" --engine "$label" "$ref" --engine fast "$engine" --plugin "$label" "$lib" \
        --plugin fast "$plugin" --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
        --iterations 1000 --warmup-ms 1200 --trtexec "$trt" --output "$out/$folder" "$@"
}
paired_compute previous "$previous/trt-pack.engine" "$previous/libqkv.so" paired

for mode in graph enqueue; do
    for image in bus zidane; do
        tag="$out/$mode-$image"
        YOLO_TRACE_REQUESTS=32 "$out/kernel_trace" "$engine" "$inputs/$image.bin" "$tag.tsv" "$mode" \
            "$plugin" > "$tag.log" 2>&1
        python3 "$tools/summarize.py" "$tag.tsv" "$tag.json" >> "$tag.log"
    done
done
"$trt" --loadEngine="$engine" --staticPlugins="$plugin" --loadInputs=images:"$inputs/bus.bin" \
    --noDataTransfers --warmUp=1000 --iterations=500 --duration=0 --separateProfileRun \
    --exportProfile="$out/fast.profile.json" > "$out/fast.profile.log" 2>&1
"$out/occupancy" "$out/graph-bus.tsv" > "$out/occupancy.csv"
"$out/calibrate" > "$out/calibration.csv"
paired_compute enqueue "$engine" "$plugin" launch --enqueue enqueue
python3 "$tools/roofline.py" "$out" "$out/analysis"

# A permission failure must be visible even if timing and logical modeling succeeded.
python3 "$tools/capture_ncu.py" "$out/kernel_trace" "$engine" "$inputs/bus.bin" "$plugin" "$out/ncu"
python3 "$tools/join_ncu.py" "$out/ncu/counters.csv" "$out/analysis/kernels.csv" \
    "$out/analysis/layers.csv" "$out/ncu/measured.csv"
