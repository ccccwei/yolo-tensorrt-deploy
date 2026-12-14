sel=artifacts/yolo26m-fusion/selected
python3 tools/engine_profile/capture_ncu.py artifacts/yolo26m-roofline/kernel_trace \
  "$sel/optimized.engine" artifacts/grouped-topk-IAqxawtr/inputs/bus.bin \
  "$sel/libmultiscale.so" artifacts/recheck-multiscale-ncu --expected 143
