set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
old=artifacts/yolo26m-roofline/selected
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
python3 "$exp/bench.py" --engine old "$old/combined.engine" --engine tail "$sel/optimized.engine" \
  --plugin old "$old/libcombined.so" --plugin tail "$sel/libprojections.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" --iterations 1000 --warmup-ms 1200 \
  --output artifacts/reproduce-projection-bench
