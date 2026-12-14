# YOLO26m 注意力输入融合实验

2026-12-14，RTX 3060 12 GB，驱动 525.147.05，CUDA 11.8，TensorRT 8.6.1.6，Batch 1，640 × 640，FP16 构建，FP32 输入输出。

在上一轮已采用的延后 Sigmoid、拼接折叠、8 组 TopK 之上，第 10 和第 22 层各加入一个 QKV 布局转换插件。纯 Engine 的 GPU P50 从 **3.21643 ms 降到 3.19897 ms**，减少 **17.46 µs（0.54%）**。该版本需要额外加载共享库，保留为可选方案。对照版本和本轮的实测产物可用哈希定位。[上一轮方案](README.md) · [测量汇总与哈希](evidence/qkv/summary.json)

## 1　从全图找到重复的数据搬运

先按 Engine Inspector 的实际执行层与独立采集的逐层 profile 对齐。上一轮 Engine 有 41 个 Reformat，注意力里两段相同的转换分别出现一次。QKV 投影已由 TensorRT 卷积实现，其结果是逻辑形状 [1,512,20,20] 的 FP16 HWC8 张量。每个空间位置连续存放 512 个通道，4 个头各占 128 个通道，每头依次为 32 个 Q、32 个 K、64 个 V。

矩阵乘需要按头组织的连续数据，位置编码的逐通道卷积又需要空间布局的 V。原图先将整份投影转成线性布局，再拆出 Q、K、V，缩放 Q，最后将 V 的一份视图重新排成 HWC8。融合时选择投影后的这一段，保留卷积、两次矩阵乘、Softmax 及位置编码计算。

```mermaid
flowchart TD
    X["QKV 投影 · FP16 HWC8"] --> P["YoloQkvPackHWC8"]
    P --> Q["缩放 Q · 1×4×32×400"]
    P --> K["K · 1×4×32×400"]
    P --> V["V · 1×4×64×400"]
    P --> S["空间 V · 1×256×20×20 HWC8"]
    Q --> A["QᵀK → Softmax"]
    K --> A
    A --> B["V × 注意力权重的转置"]
    V --> B
    S --> C["逐通道 3×3 卷积"]
    B --> D["相加与输出投影"]
    C --> D
```

CUDA kernel 用一个 32×8 线程块处理 32 个位置、32 个通道。先沿通道连续读取，用共享内存转置，再沿位置连续写出。400 个位置的最后一块只有 16 个有效位置。所有线程先到达同步点，再屏蔽无效写入。Q 的缩放常量为 1/√32，按 FP16 乘法执行。V 在读取时额外写一份 HWC8 输出给位置编码分支。每处一次 kernel 启动，临时 workspace 为 0。[CUDA 实现](../../../../tools/engine_plugins/qkv_pack.cu) · [ONNX 改写与形状检查](../../../../tools/engine_plugins/fuse_qkv_pack.py)

| 独立采样指标 | 上一轮 Engine | QKV 插件版 |
|---|---:|---:|
| 全图 Reformat 层数 | 41 | 31 |
| 全图独立 Scale 层数 | 2 | 0 |
| 每次 Graph 重放的 kernel 数 | 197 | 187 |
| 第 10 层 attention 平均耗时之和 | 85.37 µs | 67.91 µs |
| 第 22 层 attention 平均耗时之和 | 85.84 µs | 68.20 µs |

逐层时间以层名中含相应模型编号及 `/attn/` 的条目求和，涵盖 QKV 投影到输出投影。CUPTI 对 bus 输入分别跟踪四次重放，四次的 kernel 计数均相同。逐层采集会扰动调度，两处约 35 µs 的局部差值不能直接代入整网延迟。[旧版 profile](evidence/qkv/ref-profile.json.gz) · [插件版 profile](evidence/qkv/pack-profile.json.gz) · [CUPTI 采集方法](../../../../tools/engine_profile/README.md)

## 2　四个候选如何取舍

先在相同的上一轮 ONNX 上做三项独立改写。初筛每组每图预热 450 ms，测 250 次，按两张图、四轮轮换顺序运行。每种方案共 2,000 次。三种候选在 21 张固定输入上均与原始 Engine 逐位一致。[初筛逐轮数据](evidence/qkv/screen.csv)

| 初筛版本 | P50 (ms) | 观察 |
|---|---:|---|
| ref，上一轮方案 | 3.17438 | 本批对照 |
| joint，七处 C3k 双路 1×1 权重和偏置按输出通道合并，共用 SiLU 后 Split | 3.17438 | 两个激活合并后出现额外切分与复制，整网持平 |
| qkv，按 Q、K、V 分区重排投影卷积的输出通道与偏置，再分别 reshape | 3.17029 | 仍有三路布局转换，差值约 4 µs，八对中五对更快 |
| hwc，先转为位置优先的四头布局再分拆与转置 | 3.18820 | 多次显式转置，整网变慢 |

第四个候选直接从上一轮 ONNX 生成插件版，独立开展正式配对测试。两个 Engine 都使用 GPU 常驻输入、单推理流、CUDA Graph 和 `--noDataTransfers`。每次预热 1,200 ms 后测 1,000 次，两张图各四轮，同一张图交替先后顺序。GPU 未锁频，首尾轮次有温度与频率漂移。各版本合并 8,000 条 GPU compute 时间计算分位数。两批有各自的对照，避免把温度变化计作改写收益。

| 正式配对 | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| ref | 3.21643 | 3.24927 | 3.26050 |
| pack | 3.19897 | 3.22144 | 3.23267 |

按图、轮次比较，8 对的 P50 全部下降，降幅在 7.57–26.31 µs 之间。测速只覆盖 bus 和 zidane 的静态输入，测量范围从 GPU 上的输入张量到 GPU 上的输出张量。[正式逐轮数据](evidence/qkv/final.csv) · [两批共 24,000 条原始 GPU 时间](evidence/qkv/compute.csv.gz)

## 3　正确性与适用范围

输出对照使用最初的 `weights/yolo26m.fp16.engine`。每个输入在每份 Engine 中重复两次，检查确定性、300×6 全部 FP32 位模式与顺序，以及 0.25 阈值后的检测框、类别和分数。

| 输入集 | 输入数 | 对比 FP32 元素 | 位差异 | 最终检测数（两版相同） |
|---|---:|---:|---:|---:|
| 仓库样例、变体及合成图 | 21 | 37,800 | 0 | 91 |
| COCO128 | 128 | 230,400 | 0 | 775 |

另用 09 注册输入程序对两张图片重放 CUDA Graph，两个版本的检测 CSV 字节一致。精度结论限定在这些输入上，完整验证集 mAP 尚未评估。插件只支持该固定形状、通道顺序及缩放常量。换模型、改尺寸或重建 Engine 后需重新验证。[21 张逐图记录](evidence/qkv/val-pack.json.gz) · [128 张逐图记录](evidence/qkv/val-pack-coco.json.gz)

## 4　构建与复测

在仓库根目录运行。以下路径对应本机保存的上一轮模型与构建缓存。其他机器按[上一轮构建步骤](README.md#在本项目复现)生成 `fast.onnx`、`selected.engine` 和 `selected.cache`，相应替换 source 和 ref。输出目录和构建前缀使用新路径。构建脚本会复制一份 timing cache，再以 FP16、1 GiB workspace 和优化等级 3 构建。

```bash
d=docs/inference-deep-dive/experiments/yolo26m-engine-operators
ref=artifacts/inference-deep-dive/yolo26m-engine-operators/defer_fold_group
source_onnx=artifacts/neck-fusion/defer-fold-grouped.onnx
out=artifacts/qkv-repro
mkdir -p "$out"
.venv-export/bin/python tools/engine_plugins/fuse_qkv_pack.py "$source_onnx" "$out/pack.onnx"
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared \
  -Xcompiler=-fPIC -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 \
  -isystem /usr/local/TensorRT/include -L/usr/local/TensorRT/lib \
  tools/engine_plugins/qkv_pack.cu -lnvinfer -o "$out/libqkv.so"
python3 "$d/build_variant.py" "$out/pack.onnx" "$ref.cache" "$out/trt-pack" --plugin "$out/libqkv.so"
```

在反序列化前加载插件。下面用独立工作目录保存 09 样例输出。直接试用本机已测产物时，可将 out 设为 `artifacts/yolo26m-graph-round2`。本机 TensorRT 日志提示链接的 cuDNN 为 8.9.0、运行时为 8.2.1，本次构建、反序列化和校验均成功。

```bash
root="$PWD"
mkdir -p "$out/demo"
(
  cd "$out/demo" || exit 1
  LD_PRELOAD="$root/$out/libqkv.so" "$root/build/release/src/yolo_registered_input" \
    "$root/$out/trt-pack.engine" "$root/images" 12 5 1
)
```

用下列命令验证固定样本。COCO128 复测时用其图片目录替换 fixtures，同时设置新的输出目录。测速的两个二进制输入来自[已有的输入准备工具](../../../benchmarks/rtx3060-grouped-topk-2026-09-14/README.md)，本机保存于下列目录中。

```bash
sh tools/engine_validation/build.sh "$out/dump_outputs"
.venv-export/bin/python tools/engine_validation/fixtures.py images "$out/fixtures"
.venv-export/bin/python tools/engine_validation/validate.py \
  --runner "$out/dump_outputs" --fixtures "$out/fixtures" --control weights/yolo26m.fp16.engine \
  --candidate "$out/trt-pack.engine" --plugin "$out/libqkv.so" --output "$out/check-fixtures"
inputs=artifacts/grouped-topk-IAqxawtr/inputs
python3 "$d/bench.py" --engine ref "$ref.engine" --engine pack "$out/trt-pack.engine" \
  --plugin pack "$out/libqkv.so" --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
  --iterations 1000 --warmup-ms 1200 --output "$out/paired"
```
