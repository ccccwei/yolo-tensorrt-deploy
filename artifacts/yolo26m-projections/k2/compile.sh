#!/bin/sh
set -eu
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC -Xptxas=-v k2.cu -o libk2.so 2>build.log || { tail -30 build.log; exit 1; }
cat build.log
