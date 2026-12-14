# YOLO26m 在这张 RTX 3060 上的计算预算

Batch 1、640 × 640 的 YOLO26m 导出图有 **20,411,132 个推理参数**。一次前向的卷积与矩阵乘合计 **34.212864 GMAC，即 68.425728 GFLOP**。按本机报告的 1.777 GHz 标称频率、稠密 FP16 Tensor Core 和 FP16 累加估算，全部乘加以峰值执行约需 **1.343 ms**，折合每秒 745 张的纯计算预算。实际 Engine 有池化、激活、布局转换、筛选和不同的内核执行效率。这个理想模型用于定位优化机会，整图延迟须实测。[NVIDIA 硬件规格](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/) · [本机 trtexec 设备信息](../../../benchmarks/rtx3060-yolo26m-2026-10-15/evidence/control.build.log)

## 如何从模型本身复算

原始输入是 `weights/yolo26m.onnx`，与实验使用的 `control.onnx` 的 SHA-256 相同，均为 `67c7c58da169e8b824fcfb44afae0e720fac9f645735c940ba1d91bdcb0e1dec`。ONNX 输入为 FP32 `[1,3,640,640]`，输出为 FP32 `[1,300,6]`。以下命令在仓库根目录运行，只使用 CPU 和现有的导出环境。脚本输出模型哈希、算子清单和总量，CSV 可与提交的逐层值逐行比较。[计算脚本](model_cost.py) · [116 个卷积与矩阵乘的逐层明细](model-layers.csv)

```bash
.venv-export/bin/python docs/inference-deep-dive/experiments/yolo26m-engine-operators/model_cost.py \
  weights/yolo26m.onnx --layers-csv /tmp/yolo26m-model-layers.csv
```

1. 按形状推断求出实际张量维度。导出图有 478 个节点，112 个卷积均携带权重与偏置，共计 224 个 FP32 initializer。按名称去重后为 20,386,752 个卷积权重和 24,380 个偏置。它们在 ONNX 中占 81,644,528 字节，按 FP16 理想打包占 40,822,264 字节。图中的 `Constant` 还存有形状和坐标常量，另行处理。
2. 卷积的直接算法对每个输出元素计算 `(Cin/group) × Kh × Kw` 次乘加。ONNX 权重第二维已包含分组效果。例如 `/model.3/conv/Conv` 输出 `[1,256,80,80]`，权重 `[256,256,3,3]`，相乘得到 `1 × 256 × 80 × 80 × 256 × 3 × 3 = 3,774,873,600 MAC`。所有卷积合计 **34,089,984,000 MAC**。
3. 批量矩阵乘的 MAC 为 `输出元素数 × 归约轴 K`。两个注意力模块各包含一对矩阵乘，例如 `[1,4,400,32] × [1,4,32,400]` 有 `1 × 4 × 400 × 400 × 32` 次乘加。4 个 MatMul 总计 **122,880,000 MAC**。
4. 这里每次乘加按 2 FLOP 计。偏置加法、Sigmoid、Softmax、TopK 比较、索引和内存搬运不计入这个矩阵计算指标。TensorRT 可以采用其他卷积算法、融合或通道补齐，所以该指标衡量模型工作量，实际芯片指令数量需要硬件分析。Ultralytics 官方检测表以一位小数列出 20.4M 参数、68.4B FLOPs，与此独立统计一致。该表的 4.7 ± 0.1 ms 取自 T4 与 TensorRT 10。[Ultralytics YOLO26 检测模型](https://docs.ultralytics.com/models/yolo26)

## 如何从本机推算理想时间

控制组构建日志记录了 CC 8.6、28 个 SM、192-bit GDDR6、标称 SM 与显存频率 1,777 / 7,501 MHz。驱动报告的最大 SM 频率为 2,100 MHz，供电、温度和负载会改变实际工作频率。GA10x 每个 SM 有 4 个第三代 Tensor Core。以每个 Tensor Core 每周期 128 次稠密 FP16 FMA 和每 FMA 2 FLOP 计算，`28 × 4 × 128 × 2 × 1.777 / 1000 = 50.950 TFLOP/s`。用实测负载时的 SM 时钟替换 1.777，可随时重算。[本机设备日志](../../../benchmarks/rtx3060-yolo26m-2026-10-15/evidence/control.build.log) · [NVIDIA GA10x 白皮书，Tensor Core 表与 GeForce 累加精度对照](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf)

| 假设（标称 SM 1,777 MHz） | 对应算力 | 68.425728 GFLOP 所需时间 | 折算图数/秒 |
| --- | ---: | ---: | ---: |
| 稠密 FP16 输入及 FP16 累加，全部乘加达到峰值 | 50.950 TFLOP/s | 1.343 ms | 744.6 |
| 稠密 FP16 输入及 FP32 累加，按 NVIDIA GeForce GA10x 白皮书中的半速比例推算 | 25.475 TFLOP/s | 2.686 ms | 372.3 |

必须看具体 tactic 使用的数学路径，Engine 的 `--fp16` 开关本身不足以确定累加精度。NVIDIA 公布的约 101 Tensor TFLOP/s 可由稠密 FP16 峰值加上 2:4 结构稀疏的两倍有效吞吐得到，本实验以稠密模型计算。对已测得的纯 Engine 中位数 `t_ms`，对应的模型有效算力为 `68.425728 / t_ms` TFLOP/s。除以对应峰值可得参考比例，其中同时混有各类非矩阵工作和调度开销。比较模型优化应在同一 Engine 测速口径下代入。[RTX 3060 发布规格](https://nvidianews.nvidia.com/news/nvidia-introduces-geforce-rtx-3060-next-generation-of-the-worlds-most-popular-gpu) · [NVIDIA GA10x 白皮书](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf)

## 显存预算与两个可以核查的热点

显存理论峰值为 `7.501 GHz × 2 × 192 / 8 = 360.048 GB/s`（十进制）。假设冷权重完整从显存读一次、权重均 FP16、另读一次 FP32 输入并写一次 FP32 输出，给出 `40,822,264 + 4,915,200 + 7,200 = 45,744,664` 字节，对应理想 **0.127 ms**。该假设省略所有中间激活、workspace 和引擎权重的布局变化。真实流量还取决于 L2 命中与重复读取，不能用 0.127 ms 给实际拷贝或访存计时。[NVIDIA 理论带宽计算](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#theoretical-bandwidth-calculation)

对一层，令 `F` 为算术工作量，`D` 为访问所选存储层级的字节数，`P`、`B` 分别为峰值算力与带宽。理想耗时取 `max(F/P, D/B)`，对应强度转折点 `P/B = 141.5 FLOP/字节`（FP16 累加，标称频率）。在取得硬件计数器前，可以先假定张量全部用 FP16，每个输入、权重、偏置只读一次，输出只写一次，据此计算**单独执行时的逻辑强度**。[NVIDIA Nsight Compute Roofline 方法](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)

| ONNX 层 | 运算量 | 假设的逻辑读写 | 强度 | 两个理想成本（计算、访存） |
| --- | ---: | ---: | ---: | ---: |
| `/model.3/conv/Conv`，256→256 的 3×3 下采样 | 7.550 GFLOP | 17.564 MB | 429.84 FLOP/B | 148.2、48.8 µs |
| `/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.0/conv/Conv`，256 组的逐通道 3×3 | 0.0295 GFLOP | 6.559 MB | 4.50 FLOP/B | 0.58、18.22 µs |

第一层值得查看 Tensor Core 使用率、tactic 和实际内核时间。第二层如果占用可观的 GPU 时间，应检查它的生产者和消费者是否已经融合、输入输出格式是否导致额外搬运。ONNX 中 `/model.3/conv/Conv` 与 `/model.5/conv/Conv` 合计占主体 MAC 的 22.1%，按 MAC 排序只能找到计算量大户。布局转换和 TopK 也可能因搬运、访存延迟或并行度占据显著时间。

要判断某个慢 kernel 是否在等显存，应把 TensorRT 层名映射到实际 kernel，并在 Nsight Compute 检查 DRAM 读写字节量和吞吐、L2 命中率、SM 吞吐与活动 warp 的 stall 原因。长记分板等待可能由依赖的内存读取引起，仍须结合 DRAM 吞吐、缓存命中率和访问模式区分带宽饱和与访存延迟。单一利用率以及理想预算与实测时间的差都无法给出“可省的毫秒数”。[Nsight Compute 分析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
