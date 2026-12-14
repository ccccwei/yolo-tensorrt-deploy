set -e
export PYTHONPATH=artifacts/yolo26m-sub3/pylib
p=.venv-export/bin/python
src=tools/engine_plugins
prev=artifacts/yolo26m-projections
base=artifacts/yolo26m-roofline
sel=artifacts/yolo26m-fusion/selected
lib="$sel/libmultiscale.so"
graph="$sel/optimized.onnx"
results=artifacts/recheck-multiscale
mkdir "$results"
"$p" "$src/check_front.py" "$prev/ptail.onnx" "$graph" "$lib" "$results/first.json"
"$p" "$src/check_narrow.py" --mid "$prev" "$graph" "$lib" "$results/middle.json"
"$p" "$src/check_softmax.py" "$lib" "$prev/engines/ptail.cache" "$results/softmax.json"
"$p" "$src/check_projection_graph.py" "$base/narrow.onnx" "$graph" "$lib" \
  "$results/projections.json" --cache "$base/narrow-base.cache" \
  --cases entry4 up40 join19 dual4 inner4 exit4 dual6 inner6 exit6 dual13 inner13 exit13 dual19 inner19 exit19
"$p" "$src/check_projection_graph.py" "$base/narrow.onnx" "$graph" "$lib" \
  "$results/forced.json" --cache "$base/narrow-base.cache" --force-tactic \
  --cases up40 join19 exit4 inner6 exit6 inner13 inner19
