# YOLO26m 在 RTX 3060 上的 3 ms 纯推理实验

2026-12-14 · 第三轮 · 静态 Batch 1 · 640×640 · FP16 · 单推理流

**同批对照上一轮 QKV 版，新版 GPU P50 从 3.19678 ms 降至 2.94409 ms，减少 252.69 µs（7.90%）。** 单独和最初的 FP16 Engine 配对，P50 从 3.31470 ms 降至 2.96143 ms，减少 10.66%。原始输入输出接口、图片前处理、阈值及后处理保持不变。两个对照各自的 8 组配对里，新版中位数全部更低。

三批新版的整体 P99 都在 3 ms 内。26,000 次中有 37 次达到或超过 3 ms，最慢 3.03516 ms。若把目标定义为每帧严格小于 3 ms，本次仍有超时。结果仅适用于下面的 GPU 计时范围。

[直接运行和重建](#运行与重建) · [校验和复测](#校验和复测) · [数据与哈希](evidence/sub3/summary.json) · [上一轮 QKV 融合](qkv-pack.md) · [原模型结构](../../yolo26m-architecture.md)

## 测量方法与结果

本机 GeForce RTX 3060 12 GB，驱动 525.147.05，CUDA 11.8，TensorRT 8.6.1.6，未锁频。trtexec 的 CUDA Graph 已开启，输入是驻留 GPU 的 FP32 NCHW 张量，输出为 GPU 上有序的 FP32 `[1,300,6]`。计时取 `computeMs`。不含加载、读图、图像预处理、主机和设备间传输、检测框回映和结果保存。计时与正确性验证分别运行。

| 实验 | Engine | 次数 | P50 ms | P95 ms | P99 ms | 最大 ms | ≥3 ms 次数 | 图/秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 上一轮 QKV | 8,000 | 3.19678 | 3.22070 | 3.23071 | 3.26660 | 8,000 | 311.97 |
| A | 本轮 | 8,000 | 2.94409 | 2.96948 | 2.97974 | 3.00842 | 3 | 339.55 |
| B | 原始 FP16 | 8,000 | 3.31470 | 3.33301 | 3.34033 | 3.36597 | 8,000 | 301.49 |
| B | 本轮 | 8,000 | 2.96143 | 2.97974 | 2.98901 | 3.03516 | 34 | 336.95 |
| C | 本轮，连续运行 | 10,000 | 2.96484 | 2.98438 | 2.98828 | 2.99414 | 0 | 336.87 |

- A、B 分别使用 bus 和 zidane 的固定张量，每张图四轮。每轮交替两个 Engine 的先后顺序。每次独立预热 1,200 ms，再测 1,000 次。A 的 8 对 P50 分别节省 243.66–257.08 µs，B 节省 342.17–358.40 µs。同批比较能减少时钟与温度漂移造成的偏差。
- C 用 bus，预热 2,000 ms 后连续测 10,000 次，前一千次的 P50 为 2.95532 ms，最后一千次为 2.98047 ms。B 的第 2 轮 zidane 单组 P99 达 3.02075 ms，说明整批 P99 无法覆盖每个时间窗口。
- P50 用全部样本的中位数，P95、P99 在升序数组中取下标 `round((n-1) × p)`。吞吐用正式样本数除以 trtexec 的 Total Host Walltime 之和。实测的 42,000 条样本里，H2D、D2H 时长均为零。

[逐轮 A](evidence/sub3/paired.csv) · [逐轮 B](evidence/sub3/paired-original.csv) · [全部 GPU 耗时](evidence/sub3/compute.csv.gz) · [A 的命令与 GPU 采样](evidence/sub3/paired.json.gz) · [B 的命令与 GPU 采样](evidence/sub3/paired-original.json.gz) · [C 的完整日志](evidence/sub3/long.log.gz)

## 哪些计算变快了

先按 [TensorRT 性能分析指南](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)检查实际融合、布局和复制。再用 Engine Inspector 将层名映射回 ONNX。对独立采集的 bus profile 按下表范围求 `averageMs` 之和。最后用 CUPTI 分别检查四次 Graph 重放。层级计时有额外开销，收益以关闭 profiler 后的整图配对为准。

| 统计范围 | QKV 版 µs | 本轮 µs | 局部减少 µs |
|---|---:|---:|---:|
| 第 0 层含输入重排、卷积、SiLU | 171.50 | 59.65 | 111.85 |
| 第 2、4、6、8、13、16、19 层的七个完整模块 | 1,768.64 | 1,669.53 | 99.11 |
| 第 23 层分类分支的六组深度卷积和 SiLU | 151.67 | 77.25 | 74.41 |
| 第 9 层 SPPF 的池化和拼接复制 | 36.35 | 22.24 | 14.11 |

Engine 中 Reformat 条目从 31 减到 20，PluginV2 从 2 增到 10。CUPTI 的每次重放从 187 个 kernel 减到 167 个。四次新版重放的 kernel 间隙合计每帧约 14–15 µs。kernel 执行期间的访存等待也计入活动时间。这里没有逐 kernel 的 DRAM 吞吐、L2 命中率或 warp stall 计数，不能据此把剩余时长直接归因于等待显存。

[上轮逐层](evidence/sub3/previous.profile.json.gz) · [本轮逐层](evidence/sub3/fast.profile.json.gz) · [上轮 Inspector](evidence/sub3/previous.layers.json.gz) · [本轮 Inspector](evidence/sub3/fast.layers.json.gz) · [上轮 CUPTI](evidence/sub3/previous-trace.json.gz) · [本轮 CUPTI](evidence/sub3/fast-trace.json.gz)

### 1. 直接从原始 Engine 输入做首层卷积

上轮第 0 层的输入转换、3×3 卷积、SiLU 分别用约 34.62、54.96、81.92 µs。现在 [YoloRgbStem](../../../../tools/engine_plugins/stem.cu) 直接读 `[1,3,640,640]` FP32，步长 2，边缘补零。每个 warp 计算 16 个相邻输出像素的全部 64 个通道。卷积、偏置和 SiLU 都在同一内核中完成，结果通过共享内存整理成 16 字节连续写入，输出 FP16 HWC8。

卷积的 9 个空间位置按每 4 个一组补齐到 12 个，每个位置的 RGB 补一条零通道。[离线权重打包](../../../../tools/engine_plugins/fuse_stem.py)和内核按同一顺序组织数据。用稀疏输入探测原始 tactic 后，在每组内按 RG、B0 的顺序构造 `mma.sync.aligned.m16n8k16` 的片段，用 FP16 累加并加偏置。按原层的舍入边界计算 `x × (0.5 × tanh(0.5 × x) + 0.5)`，其中 tanh 使用 `tanh.approx.f32`。这种顺序影响 FP16 位模式，仅凭实数域公式相同不能判定输出相同。

实现参考了 [CUTLASS 的 Ampere 隐式 GEMM 卷积示例](https://github.com/NVIDIA/cutlass/blob/main/examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu) 和 [CUDA 11.8 PTX 指令说明](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html)。项目内核针对这一组静态尺寸编写，构建无需额外安装 CUTLASS。

### 2. 消除七处 C3k2 旁路复制

上轮把 `Concat(A, B, T)` 改成 `Concat(X, T)`，其中 `X = [A, B]`。但是两个内部 1×1 投影仍然读 B，TensorRT 为这七处 X 生成了单独的 copy。本轮[改写 14 个投影](../../../../tools/engine_plugins/widen_c3k.py)，在 OIHW 权重的输入通道维前半补零，移除对应 Split。有限输入下有

```text
原投影    Y = W × B + b
新投影    Y = [0, W] × [A, B] + b
```

Inspector 中七个 `cv1/act/Mul_output_0 copy` 条目消失。按 FP16 计算，七个完整 X 的一次读和一次写共 36.864 MB 逻辑流量，实际 DRAM 流量会受缓存影响。独立 profile 中这些 copy 原来合计 142.70 µs。两路投影和激活的层均值之和从 197.92 增至 234.44 µs，整个七模块仍然节省 99.11 µs。

[原模型计算量](model-cost.md)为 34.212864 GMAC，参数量 20,411,132。若单看这次投影扩宽，额外存储 299,008 个零系数，额外稠密乘加为 `Σ H × W × C² = 0.65536 GMAC`，其中 C 为每个分块的通道数。模型训练参数没有增加。按原模型 68.425728 GFLOP 折算，A 中新版约为 23.24 TFLOP/s。该数字用于比较相同任务的有效吞吐，无法反推出 Tensor Core 的实际利用率。

### 3. 融合分类头的六处深度卷积

P3、P4、P5 各有两组 3×3 depthwise Conv + SiLU。[YoloDwSilu](../../../../tools/engine_plugins/dw_silu.cu) 每个线程处理两个相邻通道和 2×2 个输出位置，复用一个 4×4 输入邻域。用 half2 读写，按 3×3 行顺序执行 FP32 FMA，最后加偏置，先舍入至 FP16 再求 SiLU，避免中间张量往返。层级计时中这部分从 12 个有耗时的条目减少到 6 个。

初版在 21 张输入中有 4 张的原始输出发生差异，共 14 个 FP32 值不同。问题追到 P5 首个深度卷积的通道 426（从零计），卷积核位置 `[2,0]`。权重 0.18096923828125 恰好位于 0.180908203125 与 0.1810302734375 之间。该机原卷积的探测结果对应后者，插件的普通常量转换选了前者。[打包脚本](../../../../tools/engine_plugins/fuse_dw_silu.py) 在这种中点显式选取离零更远的 FP16 值。该规则针对已验证的权重和 tactic。更换导出文件或 TensorRT 版本后必须复核。

### 4. 合并 SPPF 的连续池化与拼接

[图改写](../../../../tools/engine_plugins/fuse_sppf.py)检查输入为 `[1,256,20,20]`，三次 5×5 MaxPool 依次相连，步长为 1、四周补 2，且拼接顺序为原张量及三个中间结果。[YoloSppfHWC8](../../../../tools/engine_plugins/sppf.cu) 每个线程块负责 4 个通道，400 个线程对应 20×20 个空间位置。在 24×24 共享内存平面内用负无穷填充边界，每轮先横向再纵向求最大值，并写入最终输出的对应通道段。原先三次池化和三次独立复制合为一个 kernel。

## 尝试后未采用的方案

| 实验 | 观察与取舍 |
|---|---|
| 2× 最近邻上采样换成 512 组全 1 的 2×2 转置卷积，步长 2 | 21 张输出一致，但两处转置卷积的层均值各约 1.750 和 1.812 ms，还引入布局转换。保留 Resize。 |
| 在首层融合阶段将 persistentCacheRatio 设为 0.5 | bus 单次初筛各 500 次，P50 从 2.96545 变成 2.97778 ms，未观察到收益。保留默认值。 |
| 让 C3k 两路 1×1 投影及 SiLU 共用一个 MMA 内核 | 仅替换第 2 层时 21 张输出一致。投影及激活从约 67 µs 降到 26 µs，但新增约 43 和 14 µs 的两处拼接复制。七处全替换时 21 张原始输出均有差异，直接淘汰。 |
| 更改每个第二支路 1×1 的 dilation，促使 TensorRT 分别融合各自的 SiLU | 卷积只有一个采样点，更改间距不移动该点。21 张输出一致。独立初筛各 2,800 次，P50 从 2.90918 升至 2.92456 ms，八对都变慢。[初筛逐轮记录](evidence/sub3/dilation.csv) |

[候选层耗时与输出检查](evidence/sub3/trials.json)只用于筛选，不并入 A、B、C 正式成绩。下一处值得检查的是第 3、5、1 层的步长 2 卷积，本轮独立 profile 均值约 180、169、133 µs，其 SiLU 已融合。进一步改变卷积 tactic 需要逐位复核。第 14 层 Resize 和后面的 copy 合计约 70 µs，[第一轮融合实验](README.md)也记录了这里的拼接写入限制。

## 输出检验

精度始终以最初的 `weights/yolo26m.fp16.engine` 为对照。每张输入在每个 Engine 上重复两次，先确认运行可重复，再按位置比较 300×6 个 FP32 位模式，最后逐行比较 0.25 阈值下的原图整数框、分数、类别和顺序。

| 输入 | 图数 | FP32 值 | 位差异 | 检测结果一致 | 检测数 |
|---|---:|---:|---:|---:|---:|
| [仓库样例、变体、合成图](evidence/sub3/val-fast.json.gz) | 21 | 37,800 | 0 | 21/21 | 91 |
| [COCO128](evidence/sub3/val-fast-coco.json.gz) | 128 | 230,400 | 0 | 128/128 | 775 |
| 合计 | 149 | 268,200 | 0 | 149/149 | 866 |

另用 09 注册输入程序在两张仓库图片上运行 CUDA Graph，原版和本轮的 `detections.csv` 均为 8 个检测，文件 SHA-256 相同。本轮未评估完整验证集 mAP。以上结果仅覆盖这些样本，不能外推到所有浮点输入、其他模型、输入尺寸或不同构建环境。

## 运行与重建

在仓库根目录运行。本机已测产物放在 `artifacts/yolo26m-sub3/selected/`。需同时使用 Engine（SHA-256 前缀 `cf4b88af`）和包含四种插件的动态库（`35f953a2`）。原 Engine 和应用的默认路径均保留。加载时仅为这次进程设置 LD_PRELOAD，在反序列化前注册插件，避免同时预加载另一份 QKV 库。

```bash
root="$PWD"
out=artifacts/yolo26m-sub3/selected
demo=$(mktemp -d "$out/demo.XXXXXXXX")
(
  cd "$demo" || exit 1
  LD_PRELOAD="$root/$out/libyolo.so" "$root/build/release/src/yolo_registered_input" \
    "$root/$out/fast.engine" "$root/images" 20 8 1
)
```

要重建时，使用 Python 3.10+、ONNX、NumPy、CUDA 11.8 nvcc 和 TensorRT 8.6.1.6。[构建脚本](../../../../tools/engine_plugins/build_fast.sh)以原始 opset 16 ONNX 为起点，依次执行分组 TopK、延后 Sigmoid、折叠 Split/Concat、QKV 打包、七处投影扩宽、首层融合、六处深度卷积融合、SPPF 融合。编译目标为 sm_86，使用 FP16、1 GiB workspace 和优化等级 3。中间 ONNX 含自定义算子，需要加载匹配的插件解析。脚本只使用 timing cache 的私有副本，输出目录需为新路径。

```bash
mkdir -p artifacts
prev=artifacts/yolo26m-graph-round2
out=artifacts/yolo26m-fast-repro
.venv-export/bin/python tools/engine_plugins/check_fast.py
sh tools/engine_plugins/build_fast.sh weights/yolo26m.onnx "$prev/trt-pack.cache" "$out"
```

上例的种子缓存和测速对照来自[第二轮的构建步骤](qkv-pack.md)。可用 `PYTHON` 和 `TensorRT_ROOT` 指定构建环境。TensorRT 的日志提示链接时 cuDNN 8.9.0、实际加载 8.2.1。本机构建和校验均成功。更换库、GPU 或缓存都可能影响 tactic 和舍入，需对新产物重新校验与测速。

## 校验和复测

如直接验证本机产物，请先设置 `out=artifacts/yolo26m-sub3/selected`，并使用新工作目录。下列脚本要求已安装 OpenCV 开发包，Python 环境含 cv2。COCO128 路径指向本机准备好的平铺图片目录。[验证工具说明](../../../../tools/engine_validation/README.md)

```bash
set -e
test -s "$out/fast.engine"
work=$(mktemp -d "$out/test.XXXXXXXX")
sh tools/engine_validation/build.sh "$work/dump_outputs"
.venv-export/bin/python tools/engine_validation/fixtures.py images "$work/fixtures"
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for images in "$work/fixtures" "$coco"; do
  .venv-export/bin/python tools/engine_validation/validate.py \
    --runner "$work/dump_outputs" --fixtures "$images" --control weights/yolo26m.fp16.engine \
    --candidate "$out/fast.engine" --plugin "$out/libyolo.so" --output "$work/check-${images##*/}"
done
```

[输入准备方法](../../../benchmarks/rtx3060-grouped-topk-2026-09-14/README.md)会生成两份各 4,915,200 字节的 FP32 张量。各批分别运行，单独采集 profile。本次实际采集顺序为 A、C、B。下面沿用前面的 out 和 work。

```bash
d=docs/inference-deep-dive/experiments/yolo26m-engine-operators
inputs=artifacts/grouped-topk-IAqxawtr/inputs
prev=artifacts/yolo26m-graph-round2
trt=/usr/local/TensorRT/bin/trtexec
python3 "$d/bench.py" --engine previous "$prev/trt-pack.engine" --engine fast "$out/fast.engine" \
  --plugin previous "$prev/libqkv.so" --plugin fast "$out/libyolo.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
  --iterations 1000 --warmup-ms 1200 --output "$work/paired"
python3 "$d/bench.py" --engine origin weights/yolo26m.fp16.engine --engine fast "$out/fast.engine" \
  --plugin fast "$out/libyolo.so" --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
  --iterations 1000 --warmup-ms 1200 --output "$work/paired-original"
"$trt" --loadEngine="$out/fast.engine" --staticPlugins="$out/libyolo.so" \
  --loadInputs=images:"$inputs/bus.bin" --useCudaGraph --noDataTransfers --infStreams=1 \
  --iterations=10000 --warmUp=2000 --duration=0 --exportTimes="$work/long.json"
```

下列命令单独采集新版逐层时间和 [CUPTI 活动](../../../../tools/engine_profile/README.md)。采集上一轮时换成 `$prev/trt-pack.engine` 和 `$prev/libqkv.so`，同时更换保存文件名。

```bash
"$trt" --loadEngine="$out/fast.engine" --staticPlugins="$out/libyolo.so" \
  --loadInputs=images:"$inputs/bus.bin" --noDataTransfers --warmUp=700 --iterations=250 \
  --duration=0 --separateProfileRun --exportProfile="$work/fast.profile.json"
sh tools/engine_profile/build.sh "$work/kernel_trace"
"$work/kernel_trace" "$out/fast.engine" "$inputs/bus.bin" "$work/fast.tsv" graph "$out/libyolo.so"
python3 tools/engine_profile/summarize.py "$work/fast.tsv" "$work/fast-trace.json"
```
