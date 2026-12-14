set -e
src=tools/engine_plugins
work=artifacts/yolo26m-projections/recheck; mkdir "$work"
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
  -DYOLO_PROJECTION_SWEEP "$src/projections/stride2.cu" "$src/projections/sweep.cu" -o "$work/sweep.so"
for k in 2 13 25; do
  options=()
  limit=11
  if [ "$k" = 2 ]; then limit=9; fi
  if [ "$k" = 25 ]; then options+=(--force-tactic); fi
  PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python "$src/check_projections.py" \
    "$k" "$work/sweep.so" "$work/k$k.json" --modes $(seq 0 "$limit") --interleave \
    --rounding away --iterations 250 --rounds 7 "${options[@]}"
done
