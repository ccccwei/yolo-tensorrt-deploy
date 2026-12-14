#!/bin/bash
set -eu
cd "$(dirname "$0")"
nvcc -std=c++17 -arch=sm_86 -O3 --cudart=shared -shared -Xcompiler=-fPIC -Xptxas=-v "$1.cu" -o "$1.so" > "$1.log" 2>&1 || { tail -12 "$1.log"; exit 1; }
date
