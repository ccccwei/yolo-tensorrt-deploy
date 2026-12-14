set -e
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
(cd "$sel" && sha256sum -c SHA256SUMS)
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
  --staticPlugins="$sel/libprojections.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=1200 --iterations=1000 --duration=0
