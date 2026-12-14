# 80 × 80 上的 64 通道卷积

`mid.cu` 提供了同时支持普通和带残差的 YoloMid 插件。使用 `fuse_mid.py` 对原图改写，所有卷积权重按 TensorRT 的舍入方式先量化，再用 FP32 精确表示量化结果。最终版为 `away.onnx`，在实际应用中要使用重新运行脚本得到的模型。最初的 `mid.onnx` 仅保留作舍入反例。

普通卷积每个 CTA 计算 16×16 个位置，512 线程，实测 ptxas 每线程 71 个寄存器，40.5 KiB 共享内存。残差卷积计算 16×8 个位置，256 线程，72 个寄存器，22.5 KiB 共享内存。两个版本都没有溢出。每个 warp 处理 32 个位置 × 32 个输出通道。对输入先加载带一像素外边界的共享内存块，地址使用 XOR 变换。按 32 个输入通道为一组，逐组完成九个卷积核位置的归约。按半精度 16×8×16 MMA 计算，权重的四对数据离线交织，每线程写一个 uint4。普通卷积在加偏置后转 half，残差版先按 float 合并偏置，最后的激活乘法和跳连相加用一次 FMA。

`sweep15.json` 和 `sweep16.json` 分别是两种结构的随机微图 CUDA Event 结果。每种用两组输入，种子 23，每个候选预热 30 次、7 轮，每轮 350 次。mode 0 先走完每个卷积核位置的 64 个输入通道，再走下一个卷积核位置，逐位检查失败。mode 1–9 均先走完第一组 32 个通道的九个位置，再处理下一组，逐位检查通过。普通卷积 mode 8 的每轮均值中位数为 13.57 µs，对照为 17.20 µs。残差卷积 mode 2 为 15.66 µs，对照为 19.33 µs。两张图的对照 tactic 都匹配原图。微图性能需要另用整图实测确认。

从仓库根目录运行。微图初版和最终版的逐位检查报告分别是 `check.json`、`away.json`。在最终版本中，8 个 x 4 组 FP16 输入的 13,107,200 个结果全部逐位相同。

```bash
set -e
m=artifacts/yolo26m-fusion/mid
old=artifacts/yolo26m-projections
p=.venv-export/bin/python
export PYTHONPATH=artifacts/yolo26m-sub3/pylib:tools/engine_plugins
tmp=$(mktemp -d)
"$p" "$m/fuse_mid.py" "$old/ptail.onnx" "$tmp/candidate.onnx"
nvcc -std=c++17 -arch=sm_86 -O3 -Xcompiler=-fPIC -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 \
   -isystem /usr/local/TensorRT/include -L/usr/local/TensorRT/lib -lnvinfer --cudart=shared -shared \
   "$m/mid.cu" -o "$tmp/mid.so"
"$p" "$m/check_mid.py" "$old" "$tmp/candidate.onnx" "$tmp/mid.so" "$tmp/check.json"
```
