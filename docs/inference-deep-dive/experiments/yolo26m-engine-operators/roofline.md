# YOLO26m 在 RTX 3060 上的 Roofline 与 Kernel 分析

2026-12-14 · Batch 1 · 固定 640×640 · TensorRT 8.6.1.6 · CUDA 11.8 · 单流纯推理

**结论。** 当前 `fast.engine` 开启 CUDA Graph 后，三批独立对照中的 P50 为 2.923–2.943 ms。98 个 TensorRT 内置卷积层占跟踪到的 kernel 累计时间 **83.13%**。单次最慢的是第 3、5 层。若要把 P50 压到 2.8 ms，更值得先检查第 1 层、两个早期模块的输出投影，以及第 2 层内部四个窄卷积。这七个卷积占 15.64% 时间，离各自计算或读写参照线的距离更大。

**后续硬件验证已完成。** 本页保留最初的逻辑 Roofline、CUPTI、资源估算及第一次遇到权限限制的过程。随后在同一张卡上完成了 [Nsight Compute 硬件采样与窄卷积优化](nsight-compute.md)，基线与合并版同批 P50 从 2.96753 降至 2.90186 ms。[实测 Roofline 图](evidence/ncu/hardware.png) · [改写前后计数器](evidence/ncu/experiment/comparison.csv)

[延迟及哈希](evidence/roofline/benchmarks.json) · [154 个执行层](evidence/roofline/layers.csv) · [167 次 kernel 调用](evidence/roofline/kernels.csv) · [分析汇总](evidence/roofline/summary.json) · [插件机器指令](roofline-sass.md) · [复现实验](#8-复现实验)

## 1. 先确定实际速度

### 1.1 测量条件

- 显卡为桌面 RTX 3060 12 GB，GA106，28 个 SM，驱动 525.147.05。未锁频。TensorRT 提示链接 cuDNN 8.9.0、实际加载 8.2.1，所有测试使用同一运行环境。切换环境后需重新验证。
- 原始模型为 [YOLO26m](../../yolo26m-architecture.md)，上轮对照为 [QKV 融合版](qkv-pack.md)，本轮研究对象为[第三轮选定的 Engine](sub3.md)，SHA-256 前缀 `cf4b88af`。基准插件库前缀为 `35f953a2`。实验 C 只替换插件库，保留完全相同的 Engine 文件。详见[设备、文件和输入哈希](evidence/roofline/benchmarks.json)。
- 两份真实图片经同一路径预先生成 FP32 NCHW 输入。每次推理从设备上的 `[1,3,640,640]` 到设备上的 `[1,300,6]`。时间取 trtexec 的 GPU Compute Time，包含图内检测头与 TopK。不含模型加载、图片解码、预处理、H2D、D2H、坐标回映和保存。
- 每批按 bus、zidane 各四轮，每轮两个配置，交替先后次序。每个进程预热 1,200 ms，再取 1,000 次，合计每配置 8,000 次。每批独立比较，不能直接拿不同批次的最小值相减。GPU 频率与温度采样见 [A](evidence/roofline/paired.json.gz)、[B](evidence/roofline/launch.json.gz)、[C](evidence/roofline/sppf.json.gz)。
- P50 为样本中位数，P95、P99 取升序数组下标 `round((n−1)×p)`。吞吐为总样本数除以 trtexec 各进程的正式测量 wall time 之和。[48,000 次 GPU 时间](evidence/roofline/compute.csv.gz)均已核查 H2D、D2H 时长为零。逐层、CUPTI、NCU 和正式测速分开运行。

### 1.2 三组配对结果

| 批次 | 配置 | P50 ms | P95 ms | P99 ms | 最大 ms | 图/s |
|---|---|---:|---:|---:|---:|---:|
| A | 上轮 QKV 版，Graph | 3.17651 | 3.20752 | 3.21533 | 3.22656 | 314.60 |
| A | 当前版，Graph | 2.92346 | 2.95532 | 2.96436 | 2.99219 | 341.72 |
| B | 当前版，直接 enqueue | 3.11377 | 3.13647 | 3.14282 | 3.16626 | 320.86 |
| B | 当前版，Graph | 2.94312 | 2.96851 | 2.97681 | 2.99097 | 339.15 |
| C | 当前版，Graph | 2.93176 | 2.95618 | 2.96558 | 2.98596 | 341.50 |
| C | SPPF 64 位访存实验，Graph | 2.92065 | 2.94702 | 2.95630 | 2.98193 | 342.23 |

[A 逐轮](evidence/roofline/paired.csv) 的 8 对中位数全部下降，合并后节省 253.05 µs（7.97%）。[B 逐轮](evidence/roofline/launch.csv) 只改变 CUDA Graph 开关，8 对全部下降，合并后节省 170.65 µs（5.48%）。这是现有 Graph 已经获得的收益。[C 逐轮](evidence/roofline/sppf.csv) 的插件实验见第 6 节。

本次三批当前版 Graph 各 8,000 次均低于 3 ms。但[第三轮实测](sub3.md)曾记录 26,000 次中 37 次达到或超过 3 ms。P99 达标和每帧硬实时保证要分开判断。这里的测速输入只有两份，149 张是另外进行的正确性检查。

## 2. 从层名追到 GPU 指令

### 2.1 三种计时各自回答什么

| 数据 | 为什么测 | 本轮读数 |
|---|---|---|
| 关闭 profiler 的 trtexec | 用户关心的整图 GPU 时间 | 批次 B 的 Graph P50 为 2.94312 ms |
| TensorRT 独立 profile | 找贵的 Engine 层、融合与重排 | bus 的 802 次层级采样，各层均值和 3.27920 ms |
| CUPTI Activity | 找每次 launch 的形状、资源和 GPU 时间及间隙 | 两张图共 64 次 Graph，kernel 时长和均值为 3.10188 ms |
| CUDA Occupancy API | 当前 block 在每个 SM 理论上能同时驻留几个 | 见 [kernels.csv](evidence/roofline/kernels.csv) |
| Nsight Compute | 测硬件单元、各级缓存和 warp 指标 | 初次受限，后续[已完成硬件采集](nsight-compute.md) |

逐层测量有事件及同步开销，CUPTI 也会扰动执行。后两种时间与第一行既有采集方法差异，也有均值与分位数差异。不要把 3.27920 减去 2.94312 后解释成模型浪费的时间。[TensorRT 性能分析说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)

### 2.2 层与 kernel 如何配对

1. 加载 [Engine Inspector](evidence/roofline/fast.layers.json.gz) 和 [TensorRT 层耗时](evidence/roofline/fast.profile.json.gz)，逐行核对名称、唯一性、顺序。175 个条目中有 7 个 Constant 和 14 个 NoOp，耗时都是零，留下 154 个活动层。
2. [采集程序](../../../../tools/engine_profile/kernel_trace.cpp)先普通 enqueue 一次，按选定模式预热 24 次。每个请求同步，记录从发出到完成的时间窗口。检查 CUPTI 丢弃数和 memcpy 记录。Graph 与 enqueue 各两张图、每图 32 次，共 **128 帧、21,376 次 kernel launch**。
3. 每帧按 GPU 开始时间排序，比较全部 167 次调用的符号、三维 grid、三维 block、寄存器、静态及动态共享内存。本次 128 帧的签名序列一致，均为单流。相同名字在不同层复用，共 65 个符号，不能只靠名字连接两张表。Graph 内多次调用还可能共享同一个 correlation ID。
4. [离线分析器](../../../../tools/engine_profile/roofline.py)用 102 个 tactic 名称匹配实际 kernel 符号，并检查插件、Reformat、Softmax、Resize、PointWise 的符号类型。在此构建中，两处 `_aACCESS` 且带通用激活表达式的卷积后各有一个独立 PointWise，分别对应 K116–117 和 K139–140。最后一个 Myelin 子图对应 K156–167。其余 151 层各对应一个 kernel。
5. K 从 **1** 开始计数，一个图内顺序号对应一次调用。CSV 的 `layer_id` 从 1 开始数活动层，`inspector_index` 是从 0 开始的原 Inspector 下标。文中“第 3 层”指模型路径 `/model.3/`，它在本次执行中对应 K14。这个映射依据当前 Engine 的结构与顺序，重建后会检查不一致并拒绝硬套。它并非从 NVTX 直接得到的归属。

### 2.3 时间线上还剩多少空档

| 模式 | 输入 | 32 帧 GPU 跨度中位数 µs | 无 kernel 活动的间隙中位数 µs |
|---|---|---:|---:|
| Graph | [bus](evidence/roofline/graph-bus.tsv.gz) | 3,119.02 | 15.07 |
| Graph | [zidane](evidence/roofline/graph-zidane.tsv.gz) | 3,113.18 | 14.40 |
| enqueue | [bus](evidence/roofline/enqueue-bus.tsv.gz) | 3,227.59 | 110.04 |
| enqueue | [zidane](evidence/roofline/enqueue-zidane.tsv.gz) | 3,241.24 | 109.91 |

跨度为第一个 kernel 开始到最后一个结束。把所有活动区间取并集，跨度减去并集时长就是空档。计算各类 kernel 占比时用各自时长之和，保留少量活动重叠。两种分母有区别。Graph 下观测到的帧内空档只有约 15 µs，即使全部消除也无法独立满足从 2.943 到 2.8 ms 所需的约 143 µs。这里看不到 kernel 内部等待内存的周期，也看不到第一个 kernel 之前的 host 延迟。

## 3. 这张卡能跑多快

### 3.1 工作量口径

[原 ONNX 计算清单](model-cost.md)给出 20,411,132 个参数、34.212864 GMAC、68.425728 GFLOP。1 MAC 计一次乘和一次加。激活、池化、排序等另用时间衡量。为同一任务比较版本，使用原始 68.425728 GFLOP 除以实测毫秒数。批次 B 的当前版约 **23.25 TFLOP/s 等效吞吐**。

本轮用 Inspector 再算一次图改写后的工作量。卷积取输出元素数乘以 `卷积核高 × 宽 × 输入通道 / 分组数`，再用权重数和输出通道数交叉核对。矩阵乘按转置后的归约维 K 计算。首层每输出按 27 MAC，深度卷积按 9 MAC。七处投影扩宽使图增加 0.65536 GMAC，得到 **34.868224 GMAC / 69.736448 GFLOP**。这一数值用于本页分层分析。首层内核实际采用 K=48 的补零 MMA，其他 tactic 也可能有填充，故分层 FLOP 仍是算法工作量，不代表实际执行的指令数。

### 3.2 设备峰值与本机校准

[硬件推导](model-cost.md)使用 28 个 SM、标称 1,777 MHz 和稠密 Tensor Core。按 [NVIDIA Ampere 白皮书](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf)计算，FP16 累加理论约 50.95 TFLOP/s，FP32 累加参考约 25.48 TFLOP/s，显存标称 360.048 GB/s。时钟会浮动。A 中 GPU 占用采样达到 90% 的时段，两组 SM 频率中位数均为 1,897 MHz，B 中 Graph 组为 1,882 MHz。

增加[独立微基准](../../../../tools/engine_profile/calibrate.cu)。CUDA Event 同流计时，每种操作预热 20 次，再轮换顺序测 9 轮，取速率中位数。[每轮原始时间和工作量](evidence/roofline/calibration.csv)

| 微基准 | 每次操作 | 每轮次数 | 中位数 | 9 轮范围 |
|---|---|---:|---:|---:|
| uint4 连续复制 | 128 MiB 读 + 128 MiB 写，非零伪随机内容 | 32 | 332.565 GB/s | 332.490–332.644 |
| cuBLAS FP16 输入，FP16 累加和输出 | 4096³ GEMM，2×4096³ FLOP | 16 | 45.324 TFLOP/s | 44.629–45.978 |
| cuBLAS FP16 输入，FP32 累加和输出 | 同规模 GEMM | 16 | 23.759 TFLOP/s | 23.283–25.258 |

大矩阵和连续访问为本机提供了两个有实测依据的参照。卷积形状、残差、缓存和调度与微基准不同。小张量可能命中 L2，让逻辑带宽超过复制参照。占微基准速率 51.3% 的整图等效吞吐也不能解读成 Tensor Core 活跃率。

### 3.3 每层怎样计算 Roofline

对一个活动层令 F 为上述算法 FLOP，D 为一次读取每个输入、内嵌卷积权重与偏置、一次写出每个输出的逻辑字节数。按实际数据类型计 FP16 两字节、FP32 四字节。残差支路作为输入计入。插件系数已经列为输入，不能再加一次。重排的读和写均计入。未计向量布局补齐、层内 workspace 和 cache 回写。两处双 kernel 卷积和 Myelin 使用层边界字节，不把未知内部流量分配给子 kernel。

```text
算术强度             I = F / D                         [FLOP/B]
等效算力             P = F / GPU时间(µs) / 10⁶        [TFLOP/s]
逻辑读写率           B = D / GPU时间(µs) / 10³        [GB/s]
大矩阵计算参照       T算 = F / 45.3244 / 10⁶          [µs]
连续复制参照         T搬 = D / 332.5645 / 10³         [µs]
可完全重叠时的参照   T参 = max(T算, T搬)
转折点               45.3244 × 1000 / 332.5645 = 136.29 FLOP/B
```

![109 个包含乘加的执行层在本机经验 Roofline 上的位置](evidence/roofline/roofline.png)

图中斜线来自复制微基准，水平线来自 FP16 累加 GEMM。点使用 64 帧 Graph 的 kernel 均值，每层按首次调用的 K 编号标注。左侧优先排查数据流，右侧优先排查计算路径。实际判因仍需结合硬件计数器。部分点重合，精确数据见 [layers.csv](evidence/roofline/layers.csv)。深度卷积实际走 FP32 FMA，图中共用 FP16 参照只便于比较，不能据此计算其真实管线利用率。

- 109 个含乘加的活动层里，60 个的计算参照较高，合计约 1,903.03 µs，49 个的搬运参照较高，合计约 826.26 µs。
- 另外 45 层包含重排、逐点运算、池化、Softmax、检测结果生成等。它们共约 372.59 µs。CSV 将未计数的数学操作标作 `unpriced_math`，FLOP 栏的零表示在本口径下没有计入 MAC。它们不参加双对数散点图。
- 全部层的边界逻辑读写相加约 **456.105 MB**。这里相邻层的写出和下一层读取都会计算。真实 DRAM 读写可能因缓存减少，也可能因重复读取、对齐与临时空间增加。不能将 456 MB 当成显存占用或实测总线流量。

### 3.4 三个不同的理想时间

| 计算方法 | 时间 | 用途 |
|---|---:|---|
| 原始 68.426 GFLOP ÷ 标称 50.95 TFLOP/s | 1.343 ms | 假设只有矩阵计算且全程峰值 |
| 当前 69.736 GFLOP ÷ 实测大 GEMM 45.324 TFLOP/s | 1.539 ms | 换成本机算力参考，仍未计其他操作 |
| 逐层取计算及搬运较大者，再对 154 层求和 | 标称 1.816 ms / 本机实测参照 2.013 ms | 粗略考虑不同层的限制与串行依赖，定位偏离较大的区域 |

**2.013 ms 是分析参照，不能当成保证可达的极限。** 计算与访存不一定完全重叠，很多算子形状不足以跑满大 GEMM，逐点函数和 TopK 未计完整计算成本。另一方面缓存复用、跨层融合会减少数据流量。比如 Resize 的逻辑搬运参照 30.79 µs，实测跟踪 28.65 µs，已低于参照。不能将 3.102 与 2.013 的差额直接称作可回收的 1.089 ms。更多原理见 [Nsight Compute Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)。

## 4. 现在慢在哪里

### 4.1 先看整体时间分布

占比分母为 64 次 Graph 重放每帧 kernel 时长之和的均值 3,101.88 µs。一个融合层的完整时间算入其所属类别，例如带 SiLU、残差加法的卷积也算入卷积。内置卷积与自定义插件互斥。

| 类别 | 层数 | 时间 µs | 占比 |
|---|---:|---:|---:|
| 内置 3×3 卷积 | 44 | 1,386.66 | 44.70% |
| 内置 1×1 卷积 | 54 | 1,191.79 | 38.42% |
| RGB、SPPF、QKV、DW 插件 | 10 | 153.84 | 4.96% |
| Reformat 和 copy | 20 | 131.48 | 4.24% |
| 独立 PointWise | 17 | 88.99 | 2.87% |
| 检测结果 Myelin 子图 | 1 | 58.19 | 1.88% |
| 两个 Softmax | 2 | 37.47 | 1.21% |
| Resize | 2 | 28.65 | 0.92% |
| 注意力矩阵乘 | 4 | 24.81 | 0.80% |

98 个内置卷积层一共用 2,578.45 µs。注意力的四次矩阵乘本身占比很小，不能把这 0.8% 当成整个注意力模块的占比，其周围的卷积、重排、Softmax 分别计入其他行。

### 4.2 绝对耗时与参照差额要一起看

下表来自同一次 [Graph 跟踪](evidence/roofline/kernels.csv)。每个值单位为 µs，最后一列为跟踪均值减去两项参照中的较大值，仅用于排列实验优先级。K6–K9 的两种参照和差额先逐层计算再加总。

| 调用 | 位置 | GPU 均值 | 计算参照 | 搬运参照 | 与参照的差 |
|---|---|---:|---:|---:|---:|
| K14 | 第 3 层，256→256，3×3 下采样 | 188.03 | 166.57 | 52.81 | 21.46 |
| K26 | 第 5 层，512→512，3×3 下采样 | 177.06 | 166.57 | 38.82 | 10.49 |
| K2 | 第 1 层，64→128，3×3 下采样 | 139.92 | 83.29 | 59.56 | 56.63 |
| K6–K9 | 第 2 层内部四个 32→32 的 3×3 | 134.97 | 41.64 | 49.49 | 84.48 |
| K13 | 第 2 层 cv2，192→256，1×1 | 121.24 | 55.52 | 69.27 | 51.97 |
| K86 | 第 16 层 cv1，1×1 | 92.76 | 74.03 | 50.84 | 18.72 |
| K25 | 第 4 层 cv2，1×1 | 88.98 | 55.52 | 35.67 | 33.46 |
| K1 | 已融合的 RGB 首层 | 57.95 | 7.81 | 54.21 | 3.74 |
| K85 | 第 14 层 Resize 后的 copy | 41.88 | — | 39.41 | 2.47 |

**为什么先看 K2、K13、K25 和 K6–K9？**

- **K2** 的输入为 64×320×320，输出为 128×160×160。3.775 GFLOP / 139.92 µs 约 26.98 TFLOP/s，按边界估算读写率 141.58 GB/s。这两项都没有接近大尺寸微基准。每块动态共享内存达到 96 KiB，下面会看到它如何限制并发。优先比较更小 tile、较少流水级数的 tactic，检查能否增加并发同时维持数据复用。
- **K13** 处理 160×160 的高分辨率特征，1×1 权重较小，单层逻辑读写约 23.04 MB。计算强度 109.24 FLOP/B，低于 136.29 的经验转折。它的逻辑读写率约 190.01 GB/s。先检查上游 Concat 的写入方式和访问合并情况，再判断能否融合。若硬件读写率很低但长记分板等待高，还需要区分访问延迟与并行度不足。
- **K25** 和 K13 都是约 2.517 GFLOP。K25 的逻辑读写降到 11.86 MB，跟踪耗时仍有 88.98 µs。两个层的计算强度分处转折点两侧，适合成对检查数据形状和内核分块，不能把同一个 1×1 实现直接当成两层的最优解。
- **K6–K9** 各有约 0.472 GFLOP，输入输出均为 32×160×160。四层合计约 135 µs。两个带残差的层有额外输入。窄通道可能影响矩阵分块与数据复用。后续应比较不同 tactic 下的 Tensor 管线活跃度、有效带宽和每周期可调度 warp 数。
- **K14 和 K26** 的等效算力分别为 40.15 和 42.64 TFLOP/s，约为大 GEMM 参照的 88.6% 和 94.1%。它们各自需要 7.55 GFLOP，耗时较长符合计算规模。仅按照耗时排名就先重写这两层，很可能错过其他机会。
- **K85** 的逻辑带宽约 313 GB/s。若保持读写量不变，复制微基准只给出约 2.47 µs 差额。值得研究能否由生产者直接写进最终切片。融合还会改变其他分支的存储布局，必须比较整张图。[既往失败案例](sub3.md#尝试后未采用的方案)说明减少单个 kernel 的开销有时会增加其他 copy。

### 4.3 从 grid、寄存器与共享内存看并发

CUPTI 给出每次实际发射的网格、线程块、每线程寄存器数、静态和动态共享内存。[occupancy.cu](../../../../tools/engine_profile/occupancy.cu)结合本机 CUDA 11.8 的 `cuda_occupancy.h` 按设备分配粒度计算可驻留线程块上限。使用默认 carveout、单 block barrier 并按实测动态共享内存 opt-in。未从内核函数读出所有 launch bounds，以下为资源约束估计。每 SM 最多 48 个 warp。

| K | blocks × threads | 寄存器/线程 | 分配共享内存/块 | 块/SM 上限 | 理论 occupancy | waves |
|---|---:|---:|---:|---:|---:|---:|
| K2 | 200 × 128 | 212 | 97 KiB | 1 | 8.33% | 7.14 |
| K6、K8 | 200 × 128 | 108 | 41 KiB | 2 | 16.67% | 3.57 |
| K7、K9 | 200 × 128 | 92 | 41 KiB | 2 | 16.67% | 3.57 |
| K13 | 200 × 256 | 210 | 73 KiB | 1 | 16.67% | 7.14 |
| K14 | 50 × 256 | 210 | 73 KiB | 1 | 16.67% | 1.79 |
| K25 | 100 × 256 | 210 | 73 KiB | 1 | 16.67% | 3.57 |
| K26 | 26 × 256 | 210 | 73 KiB | 1 | 16.67% | 0.93 |
| K52，SPPF | 64 × 400 | 18 | 10 KiB | 3 | 81.25% | 0.76 |

以 K2 为例，一块 128 个线程占 4 个 warp，1 块/SM 乘 4 再除以 48 得到 8.33%。动态申请 96 KiB，结合设备保留与分配规则计 97 KiB。全卡一批理论最多驻留 28 块，200/28 得到 7.14 waves。若所有块同长且完全同步，最后剩下 4 块。实际分批并不锁步，不能按最后一批空槽直接换算损失。

167 次调用中，80 次的驻留上限单受共享内存约束，21 次同时受到共享内存和寄存器约束。这描述能放下几个 block。K26 虽然理论 occupancy 只有 16.67%，其算力已经接近大 GEMM 参照。低 occupancy 不能单独作为换内核的理由。[逐次资源行](evidence/roofline/kernels.csv) · [CUDA Occupancy 说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

## 5. 到 2.8 ms 究竟要省多少

取批次 B 同一 Engine 的 Graph P50 2.94312 ms。假设待优化区域在无 profiler 运行时的时间占比近似跟踪占比 p，局部耗时下降比例为 r，其他部分不变，则新的全图时间约为 `2.94312 × (1 − p × r)`。这是一组敏感性计算，验证仍要回到同批整图配对。

| 目标 P50 | 整图需节省 | 若只缩短全部内置卷积耗时 | 若只缩短优先的七个卷积耗时 |
|---|---:|---:|---:|
| 2.8 ms | 143.12 µs，4.86% | 5.85% | 31.09% |
| 2.5 ms | 443.12 µs，15.06% | 18.11% | 96.27% |
| 2.0 ms | 943.12 µs，32.04% | 38.55% | 超过该区域全部时间 |

七个卷积是 K2、K6–K9、K13、K25，共 485.11 µs，经验参照合计 258.57 µs。两者的 226.54 µs 差额混合了卷积与 GEMM 的算法差别、融合激活、调度与实际数据访问等因素。**现阶段有足够理由尝试 2.8 ms，尚无证据承诺能达到。** 若七个卷积只缩短 10%，按占比推算得到约 2.897 ms。若只缩短 K14、K26 的时间各 10%，则约 2.908 ms。继续做小插件也有价值，但四类插件目前只占 4.96%，即使它们全部快 10%，整图预计只节省约 15 µs。

## 6. 用一次局部改动验证推断

### 6.1 从机器指令找到一个可以直接改的点

[四类插件 SASS 分析](roofline-sass.md)显示，SPPF 源码用一个 8 字节对齐的结构保存 4 个 half。sm_86 指令却将读取拆成两条 32 位 LDG，四次写出拆成八条 32 位 STG。相邻线程取不同空间位置，输入地址差 512 字节，输出地址差 2,048 字节。

本轮只在 [sppf64.patch](evidence/roofline/sppf64.patch) 中把全局接口改为 `uint2`，在寄存器中按位打包和解包。三次 max pool 的顺序、共享内存、halo、拼接布局和 launch 维度保持不变。重新反汇编得到 1 条 `LDG.E.64.CONSTANT` 和 4 条 `STG.E.64`。每线程全局读写指令条数减半，张量有效载荷保持不变。跨线程地址跨度仍然存在。不能据此推断物理 DRAM 流量减半。

### 6.2 局部与全图验证

| 项目 | 原库 | 实验库 |
|---|---:|---:|
| K52，bus 的 32 帧均值 | 21.631 µs | 11.879 µs |
| K52，zidane 的 32 帧均值 | 21.859 µs | 10.940 µs |
| K52，两图 64 帧均值 | 21.745 µs | 11.409 µs |
| 同份 Engine、每库 8,000 次 P50 | 2.93176 ms | 2.92065 ms |
| 同份 Engine、每库 8,000 次 P99 | 2.96558 ms | 2.95630 ms |

实验库的 K52 均值减少约 47.5%。正式配对中，合并 P50 缩短 11.11 µs（0.38%）。8 对有 7 对更快，逐对节省的中位数为 8.755 µs，一对反向变慢 4.635 µs。观测收益不大，应在更长时间和更多负载下检查稳定性。以上结果说明静态指令分析找到了可改变的开销，但无法区分缓存、指令发射和显存事务分别贡献多少。

- [实验库 bus 轨迹](evidence/roofline/wide-bus.tsv.gz) · [实验库 zidane 轨迹](evidence/roofline/wide-zidane.tsv.gz) · [逐轮结果](evidence/roofline/sppf.csv)
- 与最初的 `weights/yolo26m.fp16.engine` 比较，[21 个固定输入](evidence/roofline/val-wide.json.gz)和 [COCO128](evidence/roofline/val-wide-coco.json.gz) 各自重复两次。268,200 个有序 FP32 值逐位一致，阈值 0.25 下 866 个检测也完全一致。未做全量 mAP 测试。
- 本机试验库为 `artifacts/yolo26m-roofline/libwide.so`，搭配原 `artifacts/yolo26m-sub3/selected/fast.engine`。每次只加载其中一个库。原库和默认路径保持不变。从实验库 P50 2.92065 ms 到 2.8 ms 还差 **120.65 µs**。

## 7. Nsight Compute 初次受限与后续采集

后续已用相同 Engine 与运行器完成硬件采样。详见[硬件计数器、局部改动及复测](nsight-compute.md)。以下保留初次失败的诊断过程。

### 7.1 初次采集为什么失败

本机 `/proc/driver/nvidia/params` 显示 `RmProfilingAdminOnly: 1`。首次采集时会话没有管理员计数器权限。依次尝试 trtexec 的 SpeedOfLight + LaunchStats、仅启动属性以及单帧预热后的独立采集程序，均得到 `ERR_NVGPUCTRPERM`。没有改驱动配置、重载模块或更改全局权限。详见 [NVIDIA 的权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)、[实际采集命令和状态](evidence/roofline/ncu-status.json)、[原始失败日志](evidence/roofline/ncu-capture.log)。

即使 trtexec 最后显示 PASSED，也可能没有获得任何计数器。[采集脚本](../../../../tools/engine_profile/capture_ncu.py)检查日志、报告文件、行数和关键指标。初次采集按失败返回，未写虚构的 `counters.csv` 或 `measured.csv`。另试了 Nsight Systems 2022.4.2 的 CUDA/NVTX 采集，未生成可用的 SQLite 轨迹，已结束这两次采集。报告中所有 kernel 时间和发射属性均来自独立的 CUPTI Activity 记录。

### 7.2 计数器如何补采

[采集程序](../../../../tools/engine_profile/kernel_trace.cpp)的 `ncu` 模式不启用自己的 CUPTI Activity。先执行 1 次初始化和 24 次预热，再用 `cudaProfilerStart/Stop` 包围单帧 enqueue 和同步。NCU 按 `--profile-from-start off` 只采此范围。使用 enqueue 是为了让每个调用都能单独识别。已经独立核验同一 Engine 下 enqueue 和 Graph 的调用顺序与几何一致。两者的时间与缓存状态不可互换。

采集设置为 kernel replay、不修改频率、不主动清空缓存。多轮重放可能令数据更热，指标跨轮存在偏差。必须同时记录频率、重放设置，不能拿 NCU 采样中的时间当成 Graph 的无扰动延迟。使用本机 `ncu --query-metrics --chips ga106 --query-metrics-mode all` 可以在离线设备描述中核对指标名称。查询名称不会读出真实计数。

| 要核实的问题 | 关键计数器或区段 | 设备实测后怎么判断 |
|---|---|---|
| K14、K26 是否已接近矩阵管线极限 | `sm__pipe_tensor_cycles_active`、`sm__inst_executed_pipe_tensor`、SM throughput、Tensor Roofline | 检查 Tensor 指令、实际 SM 时钟和吞吐。接近相应屋顶才考虑降低算法工作量 |
| K2 能否从更高并发获益 | LaunchStats、Occupancy、`sm__warps_active`、`smsp__warps_eligible`、issue active | 对照理论驻留与实际活跃、可发射 warp。增加驻留还要看数据复用和时延有无改善 |
| K13、K85 的 DRAM 是否饱和 | `dram__bytes_read.sum`、`dram__bytes_write.sum`、`dram__throughput` | 比较实际总线流量和逻辑边界字节。带宽已高时优先减少搬运 |
| 缓存是否减少了实际流量 | `l1tex__t_sector_hit_rate.pct`、`lts__t_sector_hit_rate.pct`、`lts__t_sectors.sum` | 和 DRAM 字节数及访问模式交叉判断，不能只看一个命中率 |
| 窄卷积、SPPF 或 DW 在等待什么 | long/short scoreboard、barrier、math pipe / LG / MIO throttle、wait、not selected | 长记分板等待可能来自有依赖的内存读取。检查同时是否缺少可发射 warp、DRAM 是否饱和。不能把 stall 百分比乘时长当作可节省时间 |

### 7.3 只补计数器，不重复整套测速

继续使用本机已经构建好的 runner 与选定库。在有计数器权限的终端从仓库根目录运行下面一组命令。采集会新建目录，已有同名目录时换新名称。在当前驱动限制下，若设备管理员允许，可在第一条 Python 命令末尾加 `--auth sudo`，只对这一条 NCU 采集及其目标进程请求系统认证。运行前应核对 runner、Engine 和插件来源及哈希。脚本不读取、存储或传递密码。

```bash
set -e
out=artifacts/yolo26m-roofline
model=artifacts/yolo26m-sub3/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
capture=$(mktemp -d "$out/recheck.XXXXXXXX")/ncu
python3 tools/engine_profile/capture_ncu.py "$out/kernel_trace" "$model/fast.engine" \
  "$inputs/bus.bin" "$model/libyolo.so" "$capture"
python3 tools/engine_profile/join_ncu.py "$capture/counters.csv" \
  "$out/analysis/kernels.csv" "$out/analysis/layers.csv" "$capture/measured.csv"
```

成功时保留 `capture.ncu-rep`、原始单位行 `raw.csv` 和 167 次调用的 `counters.csv`。[汇总程序](../../../../tools/engine_profile/join_ncu.py)检查连续 ID、未修饰的原始 kernel 符号、顺序和范围，以及耗时 ns 与读写 byte 的单位。名称不符、缺行、关键计数为 N/A 都应停止。逐层合并多 kernel 的读写字节与采样时间，再算 `F / (dram_read_bytes + dram_write_bytes)`。零流量时强度留空。计数器给出的物理读写速率与 `layers.csv` 中的逻辑速率必须分列。不能直接对各 kernel 的命中率或 stall 比例做算术平均。该路径已通过[三组真实硬件数据](evidence/ncu/baseline/summary.json)核查。

## 8. 复现实验

### 8.1 不用 GPU 即可从归档重算

在仓库根目录执行。下面读取归档的四份轨迹、四份 memcpy 表、占用率、校准、Inspector 和 profile，校验结构并重建逐层和逐次表。只依赖 Python 3 标准库。绘图另外使用 Matplotlib 和 Noto CJK 字体。

```bash
set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
e="$exp/evidence/roofline"
tmp=$(mktemp -d)
python3 tools/engine_profile/roofline.py "$e" "$tmp/rebuilt"
for name in layers.csv kernels.csv summary.json; do
  cmp "$e/$name" "$tmp/rebuilt/$name"
done
python3 tools/engine_profile/check_join_ncu.py
.venv-export/bin/python tools/engine_profile/plot_roofline.py "$tmp/rebuilt"
```

### 8.2 在 3060 上重新采集

按[第三轮构建与验证](sub3.md)准备当前 Engine、对应动态库、Inspector、上轮 Engine 和两份固定输入。使用本机 TensorRT 8.6.1.6 和 CUDA 11.8，避开其他 GPU 任务。[一键脚本](../../../../tools/engine_profile/run_roofline.sh)可用 `MODEL_DIR`、`PREVIOUS_DIR`、`INPUT_DIR`、`TensorRT_ROOT`、`CUDA_PATH` 指定环境。默认路径对应本机归档。必须使用新目录。

```bash
sh tools/engine_profile/run_roofline.sh artifacts/roofline-repro
```

脚本依次编译工具、复测 A、采集 Graph 和 enqueue、导出层级 profile、计算 occupancy、校准硬件、复测 B、生成 analysis 目录，然后尝试 NCU 和硬件数据汇总。若计数器权限不足，最后阶段返回非零，之前的表和原始数据仍可用。先根据 `ncu/status.json` 和日志判断原因。切换 TensorRT 版本或重建 Engine 后，若 tactic、层边界或调用序列有变化，必须重新核对映射规则。

### 8.3 单独复现 SPPF 实验 C

只在新目录里生成变体源码和动态库。[差异文件](evidence/roofline/sppf64.patch)可用于核查全部改动。假定沿用本机验证工具和两套输入，不修改原版源码或 Engine。

```bash
set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
out=$(mktemp -d artifacts/sppf-check.XXXXXXXX)
tools=tools/engine_plugins
model=artifacts/yolo26m-sub3/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
patch -o "$out/sppf64.cu" "$tools/sppf.cu" < "$exp/evidence/roofline/sppf64.patch"
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
  -Xcompiler=-Wno-deprecated-declarations -diag-suppress=997 -isystem /usr/local/TensorRT/include \
  -L/usr/local/TensorRT/lib "$tools/qkv_pack.cu" "$tools/stem.cu" "$tools/dw_silu.cu" \
  "$out/sppf64.cu" -lnvinfer -o "$out/libwide.so"
cuobjdump -arch sm_86 -sass "$out/libwide.so" | awk '/Function :/{f=($0 ~ /sppf/)} f && /LDG|STG/'
for images in "$verify/fixtures" "$coco"; do
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$model/fast.engine" \
    --plugin "$out/libwide.so" --output "$out/check-${images##*/}"
done
sh tools/engine_profile/build.sh "$out/kernel_trace"
for im in bus zidane; do
  YOLO_TRACE_REQUESTS=32 "$out/kernel_trace" "$model/fast.engine" "$inputs/$im.bin" \
    "$out/wide-$im.tsv" graph "$out/libwide.so"
done
python3 "$exp/bench.py" --engine wide "$model/fast.engine" --engine fast "$model/fast.engine" \
  --plugin wide "$out/libwide.so" --plugin fast "$model/libyolo.so" --bus "$inputs/bus.bin" \
  --zidane "$inputs/zidane.bin" --iterations 1000 --warmup-ms 1200 --output "$out/sppf"
```

验收时同时看局部 kernel 变化、所有原始 FP32 输出、检测行顺序，以及同批整图 P50、P95、P99 和每轮差值。一次局部加速不能替代其余检查。
