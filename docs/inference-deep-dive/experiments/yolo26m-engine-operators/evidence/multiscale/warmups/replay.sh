#!/bin/sh
set -eu
dest=$1
mkdir "$dest"
sel=artifacts/yolo26m-fusion/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
i=0
for warm in 800 1200 1200 800 1200 800 800 1200; do
    i=$((i+1))
    /usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
      --staticPlugins="$sel/libmultiscale.so" --loadInputs=images:"$inputs/zidane.bin" \
      --noDataTransfers --infStreams=1 --useCudaGraph --warmUp="$warm" --iterations=600 \
      --duration=0 --exportTimes="$dest/$i-$warm.json" >"$dest/$i-$warm.log" 2>&1
done
