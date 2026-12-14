set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
old=artifacts/yolo26m-projections/selected
sel=artifacts/yolo26m-fusion/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
dest=artifacts/reproduce-multiscale-paired
python3 "$exp/bench.py" --engine previous "$old/optimized.engine" --engine fused "$sel/optimized.engine" \
  --plugin previous "$old/libprojections.so" --plugin fused "$sel/libmultiscale.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" --iterations 1000 --warmup-ms 1200 --output "$dest"
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
  --staticPlugins="$sel/libmultiscale.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=2000 --iterations=10000 \
  --duration=0 --exportTimes="$dest/long.json"
