set -e
for name in "$@"; do
"$p" "$src/fuse_pipeline.py" "$sel/optimized.onnx" "$work/$name.onnx" --stage "$name"
flock "$work/gpu.lock" "$p" "$exp/build_variant.py" "$work/$name.onnx" "$sel/optimized.cache" "$work/variants/$name" --plugin "$work/pipeline.so" || { tail -8 "$work/variants/$name.build.log";exit 1; }
flock "$work/gpu.lock" "$p" tools/engine_validation/validate.py --runner "$verify/dump_outputs" --fixtures "$verify/fixtures" --control weights/yolo26m.fp16.engine --candidate "$work/variants/$name.engine" --plugin "$work/pipeline.so" --output "$work/val-$name" > "$work/val-$name.log" 2>&1 || tail -7 "$work/val-$name.log"
grep -E 'bit_differences|raw_identical' "$work/val-$name.log"
YOLO_TRACE_REQUESTS=64 flock "$work/gpu.lock" "$roof/kernel_trace" "$work/variants/$name.engine" "$inp/bus.bin" "$work/$name-bus.tsv" graph "$(realpath "$work/pipeline.so")" > "$work/$name-trace.log" 2>&1
date
done
