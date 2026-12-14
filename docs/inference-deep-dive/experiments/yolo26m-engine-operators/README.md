# YOLO26m 在 RTX 3060 上的算子优化

**最新实测**　[两个出口投影与 2.4 ms 实验](pipeline.md)把 RTX 3060 纯推理 P50 从 2.50684 降到 **2.35620 ms**，P99 为 2.38672 ms。149 张图片的原始输出逐位相同。连续长测 10,000 次都低于 2.4 ms，另一次交替对照有 28/8,000 次越线。

[多尺度分支、卷积与注意力](multiscale.md)进一步把纯推理 P50 从 2.66553 降到 **2.51099 ms**。与初始 FP16 同批复测，P50 降低 24.22%，149 张图片的原始输出逐位一致。预热 800 ms 的复测有 22/4,800 次超过 2.6 ms，P99 为 2.58044 ms。

[卷积与跨分支融合](projections.md)把相同输入下的纯推理 P50 从 2.90210 降到 **2.66748 ms**，P99 为 2.69727 ms。149 个输入的完整原始结果与初始 Engine 逐位一致。文中有两个批次的配对结果、硬件指标和复现命令。

[Nsight Compute 实测与窄卷积优化](nsight-compute.md)记录七个重点卷积的硬件表现和两项已验证的改动。合并版与同批第三轮基线的 P50 分别为 2.90186 和 2.96753 ms，149 张图的全部原始输出逐位一致。另见[逻辑 Roofline 与 Kernel 分析](roofline.md)及[插件 SASS 分析](roofline-sass.md)。

后续实验见[第二轮 QKV 融合](qkv-pack.md)和[第三轮 3 ms 纯推理实验](sub3.md)。第三轮与第二轮同批比较，P50 从 3.19678 ms 降至 2.94409 ms。下文保留第一轮基线和测量条件。

2026-12-03。本实验给两个 Engine 相同的 FP32 输入张量，比较它们输出有序检测结果的 GPU 时间。环境为桌面 RTX 3060 12 GB、CUDA 11.8、TensorRT 8.6.1.6、Batch 1、固定 640 × 640。选用的 Engine 保留原来的 C++ 推理接口。

**此次原始 Engine 基线为 3.339 ms，选用的组合为 3.257 ms，中位延迟减少 82 µs（2.46%）。** 与项目原有的 Grouped TopK 版直接相比，再减少 46 µs（1.40%）。按两张图、四轮分别比较，选用版本在全部 8 对中都优于两份对照。原版和选用版本按模型运算量折算的有效算力分别为 20.49 和 21.01 TFLOP/s。整图包含非矩阵算子，这个比值也受时钟影响。[逐轮数据](evidence/rounds.csv) · [原始 GPU 时间](evidence/gpu-compute.csv.gz)

| 最终同批测量，每个 Engine 8,000 次 | GPU P50（ms） | GPU P95（ms） | GPU P99（ms） | 单 stream 实测吞吐（图/s） |
|---|---:|---:|---:|---:|
| 原始 YOLO26m FP16 | 3.339 | 3.357 | 3.367 | 299.8 |
| 已有 Grouped TopK | 3.303 | 3.323 | 3.331 | 302.9 |
| 选用：延后 Sigmoid + 拼接折叠 + Grouped TopK | 3.257 | 3.277 | 3.287 | 307.1 |
| 首层补零叠加上述组合，精度未通过 | 3.363 | 3.387 | 3.393 | 297.5 |

吞吐为全部测量样本数除以各次 trtexec 正式测量的 host wall time 之和，输入已驻留设备，排除解码、前后处理和传输。项目 10 月的 4.547 ms 属于已解码图片到检测框的完整基础版请求。新旧口径应各自比较。[吞吐分母和逐次记录](evidence/throughput.json) · [历史请求基线](../../../benchmarks/rtx3060-yolo26m-2026-10-15/README.md)

**输出验证。** COCO128 的 128 张真实图片和仓库的 21 张样例/变体/合成图，共 149 个输入。选用 Engine 的 **268,200 个有序 FP32 输出与原版逐位相等**；阈值 0.25 下的 **866 个检测结果**，分数、类别、原图整数框和顺序均一致。另用两张原图运行 CUDA 前处理和 Graph 重放，两份 Engine 的完整原始输出也逐位相等；现有 C++ 注册输入程序的检测 CSV 字节一致。上述验证只覆盖实际输入集。原/选用 Engine 的 SHA-256 分别以 `b7cd6ed8`、`721ad95e` 开头。[验证汇总](evidence/validation.json) · [COCO128 逐图哈希](evidence/coco-defer_fold_group.csv.gz) · [CUDA 前处理复核](evidence/gpu-preprocess-smoke.json)

## 原模型的时间花在哪里

ONNX 有 478 个节点、**20,411,132 个推理参数**、112 个 Conv 和 4 个 MatMul。每层 MAC 等于输出元素数乘归约长度，分组卷积按每组输入通道计算。一次乘加计 2 次浮点运算，得到每图 **34.212864 GMAC / 68.425728 GFLOP**。激活、索引、排序与数据搬运另行计时。[计算方法与官方规格](model-cost.md) · [116 层明细](model-layers.csv)

本卡有 28 个 SM。按标称 1.777 GHz、稠密 FP16 输入和 FP16 累加估算，Tensor Core 峰值约 **50.95 TFLOP/s**，上述乘加全部跑满约需 **1.343 ms**，约 745 图/秒。若全部使用白皮书中 GeForce GA10x 的 FP32 累加吞吐比例，预算约 **2.686 ms**。不同层的 tactic 和实际时钟决定了这些估算的适用程度。192 位 GDDR6 的标称带宽约 **360 GB/s**。原模型构建未启用 2:4 稀疏。从纯乘加预算本身无法得出整图可以节省的毫秒数。[NVIDIA Ampere 架构白皮书](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf) · [RTX 3060 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/)

将 TensorRT 逐层计时按名称关联到 Engine Inspector，231 个条目中 199 个测到正耗时。73 个卷积层已融合 Sigmoid 和 Mul，即 SiLU。下面的百分比以独立逐层采集的 **3.751 ms 层均值之和**为分母。[逐层分析](layer-profile.md) · [完整排序](control-layer-ranking.csv) · [NVIDIA 融合分析方法](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)

| 原 Engine 热点 | 每图均值 | 优化判断 |
|---|---:|---|
| 105 个卷积 Engine 层 | 2.753 ms，73.38% | 最慢的 model.3、5、1 分别为 178、166、133 µs，三层都已融合 SiLU。model.3 一层约做 7.55 GFLOP，相当于约 42.5 TFLOP/s。 |
| 56 个 Reformat 或 copy | 0.480 ms，12.79% | 有些层搬运相同 dtype 的张量，仅改变布局或目标位置。model.14 上采样后的 copy 单独占 44.3 µs。 |
| 第一层卷积后独立的 SiLU | 82.0 µs | 26.21 MB 逻辑读写量，折算约 319 GB/s。若卷积直接输出激活值，可省一次大张量读写。首层融合试验见下文。 |
| 检测头 Myelin 融合子图 | 122.0 µs，3.25% | 包括布局、框处理、类别筛选和两个 TopK。现有逐层计时只能得到这段的合计值。 |

## 计算、空档和搬运

用 CUPTI 跟踪预热后同一张 bus 图的四次 Graph 重放。原版每请求执行 **211 个 kernel**。104 次 xMMA 卷积或矩阵乘合计 **2.678 ms**。从首个 kernel 开始到最后一个结束，中间没有本进程 kernel 活动的区间合计 **18.7–19.4 µs**。即使消除所有这些空档，这项收益也只在几十微秒以内。[完整 kernel 轨迹与统计](kernel-activity.md)

早期分析中 model.14 的 copy 若按读写各一次计算，13.107 MB / 44.3 µs ≈ 296 GB/s 逻辑带宽。后续对第三轮版本[完成实际采样](nsight-compute.md)，对应 K85 的 bus 读写率约 312.54 GB/s，DRAM 吞吐为持续峰值的 88.37%。不同版本和计时方式需分开看。

## 验证过的优化

1. **Resize + Concat CUDA 插件。** 将 neck 两处 2× 最近邻上采样、通道拼接分别编入一个 `IPluginV2DynamicExt`，输入输出均为 FP16 HWC8。两个尺寸共 8,192,000 个 FP16 值与 CPU 参考按位一致。调用数从 211 降到 203，第一批原版与插件的整网 P50 均为 3.301 ms。原版的跳接卷积已能直接写拼接目标，插件增加了对这条分支的显式复制。两个插件 kernel 合计约 80.3 µs，抵消了省下的上采样与重排成本。[实现、构建与位级检查](../../../../tools/engine_plugins/README.md)
2. **折叠 8 处按原顺序拼回的通道分块。** 若 `Split(x) → a,b`，后续 `Concat(a,b,tail)` 的轴和顺序都与完整拆分一致，可以直接取 `Concat(x,tail)`，其他分支继续读原来的切片。单独改写后，整网 P50 从 3.317 降至 3.308 ms，8 个图/轮次对照均有下降。[图改写](../../../../tools/engine_plugins/fold_split_concat.py)
3. **延后检测头 Sigmoid。** 原图计算 8,400 个位置 × 80 类的概率。对有限 logits，每个位置先求最大 logit，再取概率。选定 300 个位置后，只需计算这 300 × 80 个类别概率。两次 TopK 的排序仍在概率上执行，特别保留了概率舍入和并列情况。Sigmoid 的逻辑元素数从 **672,000 降到 8,400 + 24,000 = 32,400**。该改写能与 8 组 Grouped TopK 以及拼接折叠一起使用，收益由组合后 Engine 实测。[图改写](../../../../tools/engine_plugins/defer_head_sigmoid.py) · [Grouped TopK 算法](../../../notes/11_grouped_topk.md)
4. **为首层卷积补零通道以融合 SiLU。** 保持 RGB 外部输入，内部补到 8 通道，并将新增卷积权重设为零。Inspector 确认首层卷积和激活已融合，同时引入了 Pad 与布局转换。FP16 归约和执行路径改变后，单独首层候选在 COCO128 上有 9 行跨过 0.25 阈值，最终检测数由 775 变为 772，仅 11/128 张的检测列表完全相同。该方案未通过本次精度要求。[首层实现与参考验证](../../../../tools/engine_plugins/README.md)

## 每项改动贡献了多少

下表每行的原始对照与候选都在同一批、同样的两个输入上测量。不同批次的 GPU 温度和频率会改变绝对值。前三批每个 Engine 各 4,800 个样本，最终确认各 8,000 个。构建复用相同的参考 timing cache 起点，但不同 ONNX 图还会触发不同实现选择。原版在首批用同参数重建的 P50 为 3.305 ms，原有已序列化 Engine 为 3.301 ms。[各批全部统计](evidence/summary.json) · [产物哈希](evidence/manifest.json) · [运行中时钟、温度与功耗](evidence/gpu-telemetry.csv.gz)

| 试验批次 | 同批原版 P50 | 候选 P50（ms） |
|---|---:|---|
| 插件与已有模型 | 3.301 | 原图重建 3.305；Resize + Concat 插件 3.301；已有 Grouped TopK 3.267 |
| 拼接折叠 | 3.317 | 单独折叠 3.308；折叠 + 插件 3.304；折叠 + 分组 3.266 |
| 检测头 | 3.324 | 仅延后 Sigmoid 3.304；再加分组 3.255；再加折叠 3.244 |
| 最终确认 | 3.339 | 选用组合 3.257；已有分组 3.303；含首层补零的组合 3.363（精度未通过） |

在独立的逐层复测里，检测头 Myelin 子图的平均耗时从原版 **123.5 µs** 降到原有分组版的 **97.2 µs**，再到选用组合的 **63.5 µs**。这能把主要收益定位到检测头。额外的拼接折叠、布局与构建实现也会影响其他层。逐层分析有测量扰动，数值不用来直接相加预测上表的整网 P50。[原版复测](evidence/reference.profile.json.gz) · [分组复测](evidence/previous.profile.json.gz) · [最终模型的逐层排名](evidence/selected-layer-ranking.csv) · [最终 Engine Inspector](evidence/selected.layers.json.gz)

## 在本项目复现

从仓库根目录运行。原始 ONNX、FP16 Engine 和构建后的 timing cache 应来自同一次构建。当前机器已保存 10 月的参考产物，新机器可按[配对构建说明](../../../benchmarks/rtx3060-yolo26m-2026-10-15/README.md)重新生成。每个新 Engine 使用同一初始 cache 的独立副本。TensorRT 的 tactic、布局和融合可能随构建或环境变化，重建后请重跑输出检查。

```bash
d=docs/inference-deep-dive/experiments/yolo26m-engine-operators
base=artifacts/yolo26m-2026-10-15
out=artifacts/yolo26m-fast-repro
mkdir -p "$out"
.venv-export/bin/python tools/grouped_topk.py "$base/models/control.onnx" "$out/grouped.onnx" --groups 8
.venv-export/bin/python tools/engine_plugins/defer_head_sigmoid.py "$out/grouped.onnx" "$out/defer-group.onnx"
.venv-export/bin/python tools/engine_plugins/fold_split_concat.py "$out/defer-group.onnx" "$out/fast.onnx"
python3 "$d/build_variant.py" "$out/fast.onnx" "$base/engines/control.cache" "$out/selected"
```

本次选用的模型使用内置层，现有 C++ 程序可以直接加载。插件候选需要在反序列化之前加载对应的共享库。

```bash
./build/release/src/yolo_registered_input "$out/selected.engine" images 100 20 1
sh tools/engine_validation/build.sh "$out/dump_outputs"
.venv-export/bin/python tools/engine_validation/fixtures.py images "$out/fixtures"
.venv-export/bin/python tools/engine_validation/validate.py --runner "$out/dump_outputs" \
    --control "$base/engines/control.engine" --candidate "$out/selected.engine" \
    --fixtures "$out/fixtures" --output "$out/sample-validation"
```

测速输入是仓库两张图片经 CUDA 前处理得到的 FP32 NCHW 张量，`bus.bin` 和 `zidane.bin` 的 SHA-256 分别以 `c67c8bcf` 和 `f4b03e24` 开头。按[输入准备命令](../../../benchmarks/rtx3060-grouped-topk-2026-09-14/README.md)生成，下方假设放在 `$out/inputs/`。基准固定一个 inference stream，开启 CUDA Graph，排除 H2D/D2H。最终确认每次调用预热 1,200 ms 后采集 1,000 次 GPU 时间。两张图片、4 轮、轮换顺序，每个 Engine 8,000 次。P50 从全部样本计算，另保存逐轮配对值。GPU 时钟未锁定，有其他应用驻留显存。[基准脚本](bench.py)

```bash
python3 "$d/bench.py" --engine control "$base/engines/control.engine" --engine selected "$out/selected.engine" \
    --bus "$out/inputs/bus.bin" --zidane "$out/inputs/zidane.bin" \
    --warmup-ms 1200 --iterations 1000 --output "$out/paired"

trtexec=/usr/local/TensorRT/bin/trtexec
"$trtexec" --loadEngine="$out/selected.engine" --loadInputs=images:"$out/inputs/bus.bin" \
    --noDataTransfers --warmUp=500 --iterations=120 --duration=0 --separateProfileRun \
    --exportProfile="$out/selected.profile.json"
python3 "$d/rank_layers.py" "$out/selected.layers.json" "$out/selected.profile.json" "$out/selected.ranking.csv"
```

真实图来自 [Ultralytics COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)，压缩包 SHA-256 为 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`。将 `--fixtures` 指向解压后的 `coco128/images/train2017`，并使用新的输出目录。证据保存每张输入的哈希、原始有序输出哈希以及最终框差异。完整验证集 mAP 仍待评测。[输出检查方法](../../../../tools/engine_validation/README.md)

