# 把 YOLO26m 的层耗时对应到 Engine 的融合和布局

原始 FP16 Engine 的前三个慢层是已融合 SiLU 的 3×3 卷积。56 个有实际耗时的格式转换和拷贝共占 **0.480 ms（12.79%）**。这组数据来自 RTX 3060、TensorRT 8.6.1、`bus.jpg` 的固定 FP32 输入，无 H2D/D2H，关闭 CUDA Graph。`--separateProfileRun` 另跑逐层分析；profile JSON 记录 251 次，231 个 Engine 条目中有 199 个非零，32 个 `NoOp` 的耗时均为零。下表百分比的分母为逐层**平均值之和 3.751324 ms**。正常测速应使用关闭逐层采集的 Engine GPU 时钟区间，两者因测量开销可有差异。[原始 profile](control.profile.json.gz) · [对应的 Inspector 记录](../../../benchmarks/rtx3060-yolo26m-2026-10-15/evidence/control.layers.json) · [逐层排行和 IO 布局](control-layer-ranking.csv)

| 层或范围 | Engine 条目数 | 平均耗时之和 ms | 占比 |
| --- | ---: | ---: | ---: |
| 卷积（CaskConvolution / CaskGemmConvolution / CaskJitConv） | 105 | 2.752625 | 73.38% |
| Reformat（含显式张量拷贝） | 56 | 0.479959 | 12.79% |
| PointWiseV2 | 24 | 0.268386 | 7.15% |
| 检测头 Myelin 子图 | 1 | 0.121961 | 3.25% |
| SoftMax | 2 | 0.037353 | 1.00% |
| Resize | 2 | 0.031746 | 0.85% |
| MatrixMultiply | 4 | 0.031377 | 0.84% |
| Pooling、Scale | 5 | 0.027917 | 0.74% |
| NoOp | 32 | 0 | 0% |

## 哪些融合已经存在

按 Inspector 的 `Metadata` 中不同的 ONNX 源节点名计，**110 个 Engine 层对应两个或更多源节点**。73 个卷积层同时标有 Conv、Sigmoid、Mul；其中 13 个还含 Add。另有 7 层一次包含两个卷积名，例如 `/model.4/m.0/cv1/conv/Conv || /model.4/m.0/cv2/conv/Conv`。一个 Engine 层可能包含多个 GPU kernel，不能据层数量直接计算减少了几次 launch。`Myelin` 的 Metadata 为空，其公开名称仅给出子图首尾，因此以下表格把整组计在一行。

| 排名 | 完整层名或节点简称 | 均值 µs | 中位数 µs | 分析时应看什么 |
| ---: | --- | ---: | ---: | --- |
| 1 | `/model.3/conv/Conv` + Sigmoid + Mul | 177.8 | 177.5 | 3×3 下采样，3.775 GMAC，先核查 tactic 与计算效率 |
| 2 | `/model.5/conv/Conv` + Sigmoid + Mul | 166.3 | 166.2 | 同样是 3.775 GMAC，空间和通道尺寸不同 |
| 3 | `/model.1/conv/Conv` + Sigmoid + Mul | 133.1 | 133.2 | 输出 `[1,128,160,160]`，已含激活 |
| 4 | `{ForeignNode[/model.23/Reshape_3.../model.23/Concat_4]}` | 122.0 | 121.9 | 检测头聚合子图，包括模型内部的选择及相关操作。单个 TopK 的耗时从此行无法取得 |
| 5 | `/model.2/cv2/conv/Conv` + Sigmoid + Mul | 117.8 | 117.8 | 1×1 卷积，已含激活 |
| 8 | `PWN(PWN(/model.0/act/Sigmoid), /model.0/act/Mul)` | 82.0 | 82.0 | SiLU 自身已融合，仍与第一个卷积分别执行 |

同一 profile 中 `/model.0/conv/Conv` 用 **54.8 µs**。其后独立的 SiLU 对 `[1,64,320,320]` FP16 读取并写出，若各一次，形成约 **26.21 MB/图** 的逻辑 IO，除以 82.0 µs 得 **319.5 GB/s**。因此把激活放进卷积 epilogue 是可测候选，但新的卷积 tactic 可能改变吞吐和舍入。若保持相同输出是首要条件，比较时应同时看合并前后总时间与原始输出逐元素差异。[逐层成本模型](model-cost.md)

## 怎样衡量一次可避免的搬运

`/model.14/Resize_output_0 copy` 单层 **44.28 µs**。输入和输出都是 `[1,512,80,80]`，Channel major FP16，通道数满足 8 对齐。读或写一份为 `512 × 80 × 80 × 2 = 6,553,600` 字节。读写合计 **13.107 MB/图**，对应逻辑带宽 **296.0 GB/s**。如果上采样能直接写到拼接目的区域，这项中间读写就可能省去，收益取决于实际产生的 Engine。另一条 49.86 µs 的首层 Reformat 把 `[1,3,640,640]` 从线性 FP32 改为通道 4 对齐的 FP16。按这种打包计算，读 4,915,200 字节、写 3,276,800 字节，约 164.3 GB/s。这些结果按张量大小计算；L2 命中、工作区和 cache line 交易会改变真实的显存读写量。判断 DRAM 是否饱和需核实硬件计数器。

## 如何复算，以及怎样换一个 Engine

以下命令从项目根目录运行。`rank_layers.py` 按完整层名严格匹配两份导出，对重名或缺失记录报错。排名跳过 NoOp 与零耗时层，CSV 保留全部条目便于核对。新的 Engine 需要重新导出自己的 Inspector 与 profile，换成新的三个路径即可。[排名脚本](rank_layers.py)

```bash
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
python3 "$exp/rank_layers.py" \
  docs/benchmarks/rtx3060-yolo26m-2026-10-15/evidence/control.layers.json \
  "$exp/control.profile.json.gz" /tmp/yolo26m-control-layer-ranking.csv
```

本次 `--loadInputs=images:.../bus.bin` 的输入 SHA-256 为 `c67c8bcf7b4962b20fc6f07fb9387219e21347c8413945f925385e427aaf7834`。可以用项目的 `prepare_input` 从同一张图片生成。原 Engine 构建时使用了 `--profilingVerbosity=detailed`。如果采集新模型，保持该构建选项，再用 `--exportLayerInfo=<新路径>` 与 `--exportProfile=<新路径>` 导出。[准备输入的命令](../../../benchmarks/rtx3060-grouped-topk-2026-09-14/README.md)

```bash
/usr/local/TensorRT/bin/trtexec \
  --loadEngine=artifacts/yolo26m-2026-10-15/engines/control.engine \
  --loadInputs=images:artifacts/grouped-topk-IAqxawtr/inputs/bus.bin \
  --noDataTransfers --warmUp=500 --iterations=120 --duration=0 --separateProfileRun \
  --exportLayerInfo=/tmp/yolo26m-control.layers.json --exportProfile=/tmp/yolo26m-control.profile.json
```
