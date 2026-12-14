set -e
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
run=$(mktemp -d)
sh tools/engine_profile/build.sh "$run/kernel_trace"
for img in bus zidane; do
  YOLO_TRACE_REQUESTS=64 "$run/kernel_trace" "$sel/optimized.engine" "$inputs/$img.bin" \
    "$run/tail-$img.tsv" graph "$sel/libprojections.so"
  python3 tools/engine_profile/capture_ncu.py "$run/kernel_trace" "$sel/optimized.engine" \
    "$inputs/$img.bin" "$sel/libprojections.so" "$run/ncu-$img" --expected 159
done
