set -e
run=artifacts/reproduce-multiscale
sh tools/engine_plugins/build_multiscale.sh artifacts/yolo26m-roofline/narrow.onnx \
  artifacts/yolo26m-projections/engines/ptail.cache "$run" fused
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for tag in fixed coco; do
  images="$verify/fixtures"
  if [ "$tag" = coco ]; then images="$coco"; fi
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$run/optimized.engine" \
    --plugin "$run/libmultiscale.so" --output "$run/val-$tag"
done
