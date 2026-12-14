# YOLO26m 的算子改写实验

## 出口投影与 40×40 卷积

从仓库根目录运行 `sh tools/engine_plugins/build_pipeline.sh artifacts/yolo26m-fusion/selected artifacts/reproduce-pipeline joins`。最后一个参数省略时使用推荐的 `joins`。用 `tiles`、`exits` 可单独复现两层分块和 model.2 内外投影融合，`final` 保留第一轮组合方案。每次指定一个新目录。先加载同目录的 `libpipeline.so` 再反序列化 `optimized.engine`。旧插件与新插件须分进程测试。本机静态 640×640、Batch 1、sm_86，应用默认加载路径保持原样。

[实测与回归](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/pipeline.md) · [图改写](fuse_pipeline.py) · [出口融合](projections/exit160.cu) · [出口分块搜索](sweep_exits.py) · [40×40 分块搜索](sweep40.py) · [卷积验证](check_wide.py) · [注意力验证](check_attention.py)

## 多尺度投影、卷积与 Softmax

运行 `sh tools/engine_plugins/build_multiscale.sh artifacts/yolo26m-roofline/narrow.onnx artifacts/yolo26m-projections/engines/ptail.cache artifacts/reproduce-multiscale`。最后可选 `branches`、`conv` 或 `fused`，默认构建完整融合版。每次使用新目录。反序列化 `optimized.engine` 前加载同目录的 `libmultiscale.so`，避免与其他版本重复注册。

[实测与验证](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/multiscale.md) · [改写入口](fuse_multiscale.py) · [40×40 分块搜索](sweep40.py) · [三输出微图](check_front.py) · [3×3 微图](check_narrow.py) · [Softmax 微图](check_softmax.py)

## 卷积与跨分支融合

在根目录运行 `sh tools/engine_plugins/build_projections.sh artifacts/yolo26m-roofline/narrow.onnx artifacts/yolo26m-roofline/narrow-base.cache artifacts/reproduce-projections`。构建脚本生成配套的 `optimized.engine` 和 `libprojections.so`。加载前请确认进程中没有注册旧版同名插件。适用本机静态 640、Batch 1、RTX 3060，默认应用路径不变。

[实验报告与验证方法](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/projections.md) · [图改写](fuse_projections.py) · [CUDA 源码](projections/) · [单层搜索](check_projections.py) · [中间特征验证](check_projection_graph.py)

## 四个窄卷积与 128 位 SPPF

运行 `sh tools/engine_plugins/build_narrow.sh artifacts/yolo26m-sub3/selected artifacts/reproduce-narrow`。输入是第三轮已改写的 ONNX 和 timing cache。请使用一个新目录。新 Engine 只与配套的 `libcombined.so` 一起加载。详见[实测版本与重建方法](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/nsight-compute.md)和[独立小图回归](check_narrow.py)。

## RTX 3060 上的组合构建

从仓库根目录运行 [build_fast.sh](build_fast.sh)，依次传入原始 YOLO26m ONNX、同环境的 TensorRT timing cache 和一个新目录。生成的 `fast.engine` 要和同目录的 `libyolo.so` 配套加载。该库含首层 RGB 卷积、QKV、SPPF 和分类头深度卷积四类插件。图改写还消除了七处 C3k2 旁路复制。适用形状为 FP32 NCHW `[1,3,640,640]`，构建目标为 sm_86。详见[第三轮实测、加载与校验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/sub3.md)。

## 注意力 QKV 布局转换

[图改写](fuse_qkv_pack.py)与 [CUDA 插件](qkv_pack.cu)为 YOLO26m 第 10、22 层生成缩放后的 Q、K 和两种布局的 V。反序列化前需要加载共享库。构建、验证、配对结果和 09 程序调用方式见 [QKV 融合实验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/qkv-pack.md)。

## Resize 与 Concat 融合

在 TensorRT 8.6.1、CUDA 11.8、RTX 3060 上试验两个固定尺寸的融合点。第 11/12 层从 20×20 上采样到 40×40，第 14/15 层从 40×40 上采样到 80×80。每个输入有 512 个通道。候选 Engine 保留原来的输入、输出和权重。运行这份 Engine 的进程需要加载 `libresize_concat.so`。

模型的 ONNX Resize 使用 `nearest/asymmetric/floor` 且空间倍率为 2。对于输出像素 `(y,x)`，前 512 个通道来自粗特征图 `(y/2,x/2)` 的整数坐标，后 512 个通道取自跳接特征图 `(y,x)`。插件直接读取 FP16 HWC8 布局，每个线程一次复制 16 字节，每个 CUDA 线程块负责一个粗特征像素对应的四个输出像素。数据路径只搬运原始位串。两处融合各发射一个 kernel，临时 workspace 为 0。

原 Engine 的两处 Resize 均有下一步 copy，另一支路的卷积已直接写入 Concat 的对应切片。融合后省去一个中间张量，并增加显式跳接复制。两个融合 kernel 从张量索引推导的最低逻辑读写量合计 26.624 MB（十进制），缓存命中、对齐与访存事务会影响显存上的物理流量。融合对整个 Engine 的贡献需要通过配对实测判断。

在仓库根目录执行，输出目录使用新的空目录。示例中 `control.onnx` 是基准使用的原始 YOLO26m。

```bash
out=artifacts/neck-fusion-repro
mkdir -p "$out"
.venv-export/bin/python tools/engine_plugins/fuse_resize_concat.py \
  artifacts/yolo26m-2026-10-15/models/control.onnx "$out/candidate.onnx"

nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared \
  -Xcompiler=-fPIC -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 \
  -isystem /usr/local/TensorRT/include -L/usr/local/TensorRT/lib \
  tools/engine_plugins/resize_concat.cu -lnvinfer -o "$out/libresize_concat.so"

g++ -std=c++17 -O2 -Wno-deprecated-declarations \
  -isystem /usr/local/TensorRT/include -isystem /usr/local/cuda/include \
  tools/engine_plugins/check_resize_concat.cpp \
  -L/usr/local/TensorRT/lib -L/usr/local/cuda/lib64 \
  -lnvinfer -lcudart -ldl -o "$out/check_resize_concat"
"$out/check_resize_concat" "$out/libresize_concat.so"
```

该检查通过 TensorRT 注册表创建插件，逐像素比较两个尺寸的 8,192,000 个 FP16 位串。输入覆盖有符号零、无穷值以及携带不同载荷的 NaN。另需在完整 Engine 上使用相同输入核对原始输出。重建时其他卷积也可能改变 tactic。

```bash
cp artifacts/yolo26m-2026-10-15/engines/control.cache "$out/candidate.cache"
/usr/local/TensorRT/bin/trtexec \
  --onnx="$out/candidate.onnx" --saveEngine="$out/candidate.engine" \
  --staticPlugins="$out/libresize_concat.so" --fp16 --memPoolSize=workspace:1024 \
  --builderOptimizationLevel=3 --profilingVerbosity=detailed \
  --timingCacheFile="$out/candidate.cache" --exportLayerInfo="$out/candidate.layers.json" \
  --skipInference
```

构建配对控制 Engine 时使用相同参数及同一初始 timing cache 的另一份副本，把 ONNX 换回原模型。层耗时可在独立轮次用 `--loadEngine`、`--separateProfileRun`、`--exportProfile` 采集。插件通过 `IPluginV2DynamicExt` 和 `REGISTER_TENSORRT_PLUGIN` 注册，`trtexec` 加载候选时继续传入 `--staticPlugins`。仓库原有应用通过 `LD_PRELOAD` 可在反序列化之前注册插件。

```bash
LD_PRELOAD="$PWD/$out/libresize_concat.so" \
  ./build/release/src/yolo_baseline "$out/candidate.engine" images
```

TensorRT 利用 `supportsFormatCombination` 协商 FP16 HWC8。ONNX parser 能按未知节点的 op_type、插件版本和 namespace 查找已注册的 creator。[NVIDIA TensorRT 8.6 插件指南](https://developer.nvidia.com/docs/drive/drive-os/6.0.8/public/drive-os-tensorrt/developer-guide/index.html)

## 折叠 Split 后按原顺序拼回的张量

8 个模块沿通道将张量 `x` 拆为 `a, b`，用 `b` 执行卷积分支后，又将 `a, b` 作为最终 Concat 的前两个输入。因此 `Concat(a,b,tail)` 可以读取 `(x,tail)`，已有分支仍然引用 `b`。此变换只改变 Concat 的输入引用，既适用于原图也可叠加到上面的插件图。它给 TensorRT 一个直接复用连续通道的机会，物理复制的变化以最终 Engine Inspector 为准。

```bash
.venv-export/bin/python tools/engine_plugins/fold_split_concat.py \
  artifacts/yolo26m-2026-10-15/models/control.onnx "$out/fold.onnx"
.venv-export/bin/python tools/engine_plugins/fold_split_concat.py \
  "$out/candidate.onnx" "$out/fold-and-resize.onnx"
.venv-export/bin/python tools/engine_plugins/check_fold_split_concat.py -v
```

CPU 测试用 ONNX ReferenceEvaluator 比较不等长分块、特殊浮点位串和共用同一个 Split 的另一输出分支，并检查维度不同、片段缺失、顺序颠倒、引用重复等负例。独立折叠图可以继续使用原项目的 Engine 构建与加载方式。

## 在检测头内延后 Sigmoid

原头将三个尺度拼接为 `[1,80,8400]` logits，在所有 672,000 个位置执行 Sigmoid。第一处 TopK 每个位置只需一个类别最大分数，第二处 TopK 只需保留的 300 个位置的各 80 类分数。对有限 logits 和同一个单调非递减 Sigmoid，先选最大 logit 再算 Sigmoid，等于原来的概率最大值。按给定索引做 Gather 也与逐元素 Sigmoid 可交换。

改写对原始 `[1,80,8400]` 的轴 1 做 ReduceMax，再对 8,400 个最大值计算 Sigmoid；在独立的 `[1,8400,80]` 视图上仍沿轴 1 根据原来的 Expand 索引收集 logits，再对 24,000 个收集结果计算 Sigmoid 后展平。两个 TopK 的排序对象、参数、概率并列条件及下游索引均保留，框坐标直接沿原转置顺序传下去。稠密类分数的 Sigmoid 元素数因此减少 639,600（95.18%）；GPU 上的实际耗时取决于 Myelin 是否进一步融合或重新排布这些操作。

ONNX ReferenceEvaluator 的检查覆盖 3 类输入（随机 logits、先舍入为 FP16 的 logits、包含饱和与并列分数的 logits），每类验证 8400 个位置分数、24000 个候选分数和所有 1800 个最终输出的 FP32 位串。GPU 内部的 FP16 近似、融合边界、指数实现和并列排序需通过完整候选 Engine 另测。上述等价推导的输入域只包含有限 logits。

```bash
original=artifacts/yolo26m-2026-10-15/models/control.onnx
.venv-export/bin/python tools/engine_plugins/defer_head_sigmoid.py "$original" "$out/defer.onnx"
.venv-export/bin/python tools/engine_plugins/check_deferred_sigmoid.py "$original" "$out/defer.onnx"
```

将延后版本传给 `fold_split_concat.py` 可叠加八处 Split/Concat 折叠；将原始 Grouped TopK 图传给 `defer_head_sigmoid.py` 可研究另一种 TopK 路径。比较时固定同一初始 timing cache、同一输入和执行设置。

## 将首层卷积输入补齐到 8 通道

在 `[1,3,640,640]` FP32 输入的通道末端补 5 个零，将第一层 OIHW 权重从 `[64,3,3,3]` 扩展为 `[64,8,3,3]`，新增的 2880 个系数均为正零。对于有限输入，额外项对数学上的卷积求和贡献为零。转换检查首层卷积的分组、步长、空间补边、膨胀系数、权重共享与 SiLU 连线。位置补边、偏置和外部模型接口保留。

全尺寸输出仍为 `[1,64,320,320]`。按稠密形式，新增 294,912,000 MAC（589,824,000 FLOP）。若 Pad 完整物化为 FP32，其输出本身为 13,107,200 字节。TensorRT 可能改变物理精度、融入 Reformat 或选择不同卷积实现。需核对最终执行层中 SiLU 是否与 Conv 融合、Pad 是否产生额外写读，并测完整 Engine。

```bash
.venv-export/bin/python tools/engine_plugins/pad_stem_channels.py "$original" "$out/stem.onnx"
.venv-export/bin/python tools/engine_plugins/check_stem_channels.py "$original" "$out/stem.onnx"
```

CPU 检查从实际模型提取 Pad、卷积、SiLU，用 `18×23` 小图覆盖步长与空间边缘。检查 RGB、原权重和偏置的位串以及新增通道/权重的零值，分别对随机 `[0,1]`、零和正负输入比较 FP32 卷积及 SiLU。向量化归约的浮点加法顺序可能随输入通道数变化，因此额外通道在数学上等价也仍需验证完整 Engine 原始输出。
