#!/bin/bash
set -euo pipefail
src=../../../tools/engine_plugins
common=(-std=c++17 -O3 -arch=sm_86 --cudart=shared -Xcompiler=-fPIC -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 -isystem /usr/local/TensorRT/include -L/usr/local/TensorRT/lib)
if ! test -f qkv_pack.o; then
   nvcc "${common[@]}" -c "$src"/{qkv_pack,stem,dw_silu,sppf128}.cu
fi
for name; do
  nvcc "${common[@]}" -c -Xptxas -v "$name.cu" -o "$name.o" > "$name.log" 2>&1 || { cat "$name.log"; exit 1; }
  nvcc "${common[@]}" -shared qkv_pack.o stem.o dw_silu.o sppf128.o "$name.o" -lnvinfer -o "lib$name.so"
  grep -A4 'Compiling entry.*narrow' "$name.log"
  cuobjdump --dump-sass "$name.o" | awk '/Function/{p=($0 ~ /narrowILb1/)} p' > "$name.sass"
  echo "$name $(grep -c '0x0.*\*\/' "$name.sass")"
done
