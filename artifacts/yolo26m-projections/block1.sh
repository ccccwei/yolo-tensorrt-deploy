set -e
base=artifacts/yolo26m-roofline
run=artifacts/reproduce-projections
sh tools/engine_plugins/build_projections.sh "$base/narrow.onnx" "$base/narrow-base.cache" "$run"
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for tag in fixed coco; do
  images="$verify/fixtures"
  if [ "$tag" = coco ]; then images="$coco"; fi
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$run/optimized.engine" \
    --plugin "$run/libprojections.so" --output "$run/val-$tag"
done
PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python \
  tools/engine_plugins/check_projection_graph.py "$base/narrow.onnx" "$run/projections.onnx" \
  "$run/libprojections.so" "$run/graph.json" --force-tactic \
  --cases neck front dual inner split13 k2 k25 dual16 inner16 exit16
