# YOLO26m 多尺度分支、卷积与注意力优化

后续的[出口投影和 2.4 ms 实验](pipeline.md)以上述多尺度优化版为速度基线，拆分了两处投影的收益，并补充了连续 10,000 次长测。

2026-12-14 · RTX 3060 12 GB · CUDA 11.8 · TensorRT 8.6.1.6 · 静态 FP16 · Batch 1 · 640 × 640

**GPU 纯推理 P50 从 2.66553 降到 2.51099 ms，节省 154.54 µs（5.80%）。** P99 为 2.54163 ms。相同图片、相同轮次的 8 对比较均更快。与最初的 FP16 Engine 对照，149 张图片的 268,200 个 FP32 输出逐位相同。另一次四版复测的累计 P50 降幅为 24.22%。预热较短时有少数请求超过 2.6 ms，详情见第 1 节。

[实测版本与构建方法](#6-使用与复现) · [上轮卷积投影优化](projections.md) · [模型结构与算量](model-cost.md) · [逐轮数据](evidence/multiscale/paired/runs.csv) · [逐核数据](evidence/multiscale/groups.csv)

## 1. 2.6 ms 目标的验收结果

速度对照用[上轮选用版](projections.md) `18cff540`，同批重跑。历史 P50 为 2.66748 ms。本轮各改动依次叠加，使用相同的初始 timing cache。三个候选在正式测速中统一使用优化分块后的同一份动态库。精度对照始终用 `weights/yolo26m.fp16.engine`（`b7cd6ed8`）。未改预处理、后处理、输入分辨率、检测阈值和输出数量。

| 每版 8,000 次 | GPU 调用数 | P50 ms | P95 ms | P99 ms | 最慢 ms | ≥2.6 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous，上一轮结果 | 159 | 2.66553 | 2.69116 | 2.69727 | 2.70752 | 8,000 | 375.16 |
| branches，多尺度投影、双分支与上采样 | 144 | 2.56714 | 2.59277 | 2.60107 | 2.64502 | 101 | 389.47 |
| conv，再融合前段并替换 8 个 3×3 卷积 | 143 | 2.53125 | 2.55591 | 2.56494 | 2.57849 | 0 | 394.73 |
| **fused，再替换两处注意力 Softmax** | **143** | **2.51099** | **2.53442** | **2.54163** | **2.56299** | **0** | **398.14** |

按同图同轮的两版中位数做差，三个阶段的节省中位数分别是 **99.98、33.82、19.96 µs**，每步都是 8/8 更快。最终相对上一版，每对节省 142.58–160.83 µs，中位数 153.69 µs。这个统计量与各版本全部样本的 P50 之差定义不同。

**独立长测。** 用 bus 预热 2 秒后连续跑 10,000 次，P50 为 2.52832 ms，P95 为 2.53711 ms，P99 为 2.53955 ms，最慢 2.54883 ms。前一千次和最后一千次的 P50 分别为 2.52417 和 2.53125 ms。两轮合计 18,000 次均低于 2.6 ms。[长测统计](evidence/multiscale/long-stats.json) · [原始时间](evidence/multiscale/long.json.gz)

**测量条件。** [bench.py](bench.py) 对 bus、zidane 两个固定 FP32 输入，各运行四轮。用平衡交叉顺序，让每版在每张图的四个出场位置各出现一次。每个进程预热 1,200 ms 后跑 1,000 次。trtexec 单流、CUDA Graph、输入常驻设备，计 GPU Compute Time。各次输入和输出传输计时均为零。未计解码、传输、CPU 提交、构建、反序列化和预热。P50 为合并样本中位数，P95、P99 按升序下标 `round((n−1)×p)` 取值。图/秒用 8,000 除以 8 次正式测量的 host wall time 总和。

本次四阶段测试未锁频，观察到 51–74°C。GPU 利用率至少 90% 时，上一版和最终版 SM 频率中位数分别为 1,845 和 1,837 MHz。TensorRT 提示链接 cuDNN 8.9.0、实际载入 8.2.1，所有候选在相同环境比较。两张图的重复测量无法代表所有部署负载，不能作为硬实时保证。

[输入及二进制哈希](evidence/multiscale/paired/inputs.json) · [逐次时间](evidence/multiscale/paired/compute.csv.gz) · [分位数及配对差值](evidence/multiscale/paired/stats.json) · [吞吐分母](evidence/multiscale/paired/host-seconds.json) · [执行命令与遥测](evidence/multiscale/paired/results.json.gz)

### 与最初的 FP16 Engine 同批复测

为了直接核对累计收益，再加入原始 Engine 和独立重建版。依然使用两图、四轮、平衡交叉顺序。每次启动预热 800 ms，计时 600 次。相较第一个表，预热和样本数量有变，分开统计。观测温度为 46–73°C。

| 每版 4,800 次 | P50 ms | P95 ms | P99 ms | 最慢 ms | ≥2.6 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 FP16 | 3.30664 | 3.34546 | 3.40277 | 3.43860 | 4,800 | 302.26 |
| 上轮投影优化 | 2.66138 | 2.69720 | 2.71973 | 2.76685 | 4,800 | 375.81 |
| 本轮实测版 | 2.50574 | 2.54364 | 2.58044 | 2.62958 | 22 | 398.86 |
| 本轮重建版 | 2.50659 | 2.54565 | 2.57330 | 2.61737 | 7 | 398.76 |

实测版相对原始 FP16 的 P50 降低 **0.80090 ms（24.22%）**，吞吐提升 **31.96%**。相对上轮降低 5.85%。两种对照均为 8/8 更快。实测版和重建版的 P50 仅差 0.85 µs，逐对比较胜负交替，未观察到足以区分两版快慢的稳定差异。

**尾延迟有波动。** 本轮实测版的 22 次超时占该批的 0.46%，全部来自 zidane。第 3 轮在第 29–35 次连续出现 7 次，第 4 轮在第 35–49 次连续出现 15 次。重建版的 7 次也集中在第 4 轮 zidane 第 37–43 次。这里按 trtexec 正式计时起点从 1 编号，全部纳入统计。该批 P99 仍低于 2.6 ms，不能承诺每次都能在 2.6 ms 内完成。按 250 ms 间隔采样的频率和温度不足以给持续几十毫秒的尖峰定因。

[四版哈希](evidence/multiscale/confirm/inputs.json) · [逐轮结果](evidence/multiscale/confirm/runs.csv) · [逐次时间](evidence/multiscale/confirm/compute.csv.gz) · [配对统计](evidence/multiscale/confirm/stats.json) · [执行与遥测](evidence/multiscale/confirm/results.json.gz) · [吞吐分母](evidence/multiscale/confirm/host-seconds.json)

### 预热多久再开始计时

固定同一份实测 Engine 和 zidane 输入，只改变预热时长。按 800、1,200、1,200、800、1,200、800、800、1,200 ms 依次启动进程，各计 600 次。此组未轮询 nvidia-smi。[复现实验脚本](evidence/multiscale/warmups/replay.sh)从仓库根目录运行，唯一参数为新输出目录。[逐次时间与输入哈希](evidence/multiscale/warmups/results.json.gz)

| 预热 | 次数 | P50 ms | P99 ms | 最慢 ms | ≥2.6 ms 次数 |
|---|---:|---:|---:|---:|---:|
| 800 ms | 2,400 | 2.50061 | 2.59174 | 2.61121 | 7 |
| 1,200 ms | 2,400 | 2.49756 | 2.53137 | 2.53955 | 0 |

800 ms 组在第 6 个进程的第 27–33 次又出现连续尖峰。建议本机测稳态速度时预热 1,200 ms，启动到首个结果另行计时。本组中位数只差 3.05 µs，主要差别在尾部。预热会增加启动成本，不能把这段时间算作推理提速。两种条件各只有四个进程，尚不能确定尖峰的硬件原因。

## 2. 从计算图追踪到实际调用

用 [fuse_multiscale.py](../../../../tools/engine_plugins/fuse_multiscale.py) 固定改写顺序。ONNX 节点数从 420 降到 347，普通 Conv 从 89 降到 63，Concat 从 19 降到 9，剩余的一处 Resize 并入投影。两个 Softmax 均改为固定形状插件。最终图含 17 个 YoloProjection、5 个 YoloDual、8 个 YoloMid、1 个 YoloFront 和 2 个 YoloSoftmax400。卷积与激活仍由这些插件执行，ONNX 节点数不能直接换算为运算量。

表中 K 为各 Engine 从 1 开始的 GPU 调用序号。CUPTI 另行记录两张图各 64 帧，核对每帧的流、顺序、kernel 符号、grid、block、寄存器和共享内存。每格为同组各核中位数之和，单位 µs。跟踪顺序为 bus 旧→新、zidane 新→旧。逐段数据用于解释原因，最终加速采用第 1 节的交替计时结果。

| 区域 | previous → fused | bus | zidane |
|---|---|---:|---:|
| model.2 共享特征 | K3+4 → K3 | 62.12 → 53.19 | 61.89 → 53.31 |
| model.4 两臂和激活 | K13+14+19 → K12 | 30.10 → 11.23 | 29.57 → 11.52 |
| model.4 四个 3×3 | K15–18 → K13–16 | 75.75 → 61.22 | 71.40 → 62.84 |
| model.6 两臂和激活 | K25+26+31 → K21 | 22.51 → 9.60 | 21.84 → 9.87 |
| model.10 Softmax | K58 → K51 | 18.83 → 6.50 | 17.63 → 6.59 |
| 20²→40² 上采样、复制和投影 | K68–70 → K61 | 60.68 → 45.79 | 57.38 → 47.51 |
| model.16 四个 3×3 | K83–86 → K71–74 | 75.30 → 60.72 | 71.11 → 62.72 |
| model.19 入口复制和卷积 | K90+91 → K78 | 48.69 → 34.90 | 45.99 → 36.16 |
| model.22 Softmax | K113 → K97 | 18.91 → 6.56 | 17.63 → 6.79 |

个别投影的耗时会上升。例如 model.4 出口在 zidane 上由 76.23 增至 81.14 µs。它可以直接读取两路输入，前面的复制和两路激活省得更多。另有一个原生卷积 model.6/cv1（旧 K24、新 K20）变更了 TensorRT tactic，其启动资源相同，不能把所有变化都归到自定义插件上。[旧版层清单](evidence/projections/engines/ptail.layers.json.gz) · [最终层清单](evidence/multiscale/engines/soft.layers.json.gz)

### 新版最值得继续研究的卷积

[143 次调用的完整排名](evidence/multiscale/ranking.csv)按 bus 和 zidane 的核耗时中位数均值排序。同名 kernel 在不同位置分别计时。份额的分母为单张图 143 个中位数之和，bus 为 2,518.40 µs，zidane 为 2,592.08 µs。下表的吞吐只计[该层卷积的乘加](model-layers.csv)，包括融合激活在内的总时间用于分母。

| 排名 | 新版调用 | 卷积 | bus / zidane，µs | bus 占比 | bus 等效 TFLOP/s |
|---:|---|---|---:|---:|---:|
| 1 | K10，model.3 | 3×3，步长 2，256→256 | 181.67 / 187.90 | 7.21% | 41.56 |
| 2 | K19，model.5 | 3×3，步长 2，512→512 | 171.02 / 177.53 | 6.79% | 44.15 |
| 3 | K2，model.1 | 3×3，步长 2，64→128 | 113.81 / 117.80 | 4.52% | 33.17 |
| 4 | K9，model.2 出口 | 1×1，192→256 | 96.84 / 98.24 | 3.85% | 25.99 |
| 5 | K18，model.4 出口 | 1×1，384→512 | 78.88 / 81.14 | 3.13% | 31.90 |

K10 和 K19 都用 `0x478671be729a42e5`。每层各约 7.55 GFLOP，合计占新版逻辑矩阵工作量的 **22.68%**，占两张图的逐核时间约 **14%**。假设两层均能做到本机大 GEMM 的 45.324 TFLOP/s，约需 333.15 µs，和 bus 上的 352.69 µs 相差约 19.5 µs。这个差值仅供筛选实验，不能视为已经找到的可消除等待。

从[上一版 bus 硬件记录](evidence/projections/tail-bus.csv)看，对应的 K11 和 K23 的 Tensor 管线活跃度为 78.72% 和 86.92%，long scoreboard 等待占比为 2.73% 和 0.82%。相较之下，现版 K9、K18 对应的旧 K10、K22 的 long scoreboard 为 36.49% 和 31.07%。下一轮优先对两个投影测不同的共享内存预取深度和输入分块，比较 global load、L2、DRAM 与等待指标，同时检查寄存器数和驻留线程块数。long scoreboard 包含多种数据依赖，单靠它无法断定瓶颈在显存。

## 3. 哪些改写真正省了时间

### 3.1 多尺度双分支和上采样

[图改写](../../../../tools/engine_plugins/fuse_projections.py)复用前一轮的投影逻辑，在 model.4、6、13、19 内部做了三件事。

1. 核对两臂的输入和实际卷积权重。只有两个投影来自同一张量且前一半系数严格为零时，才跳过那一半通道。把两臂有效权重沿输出通道拼在一起，用一次 MMA 循环计算，边做 SiLU 边分开写回。前一版 TensorRT 已能把两臂卷积合在一起，但仍执行补零部分并单独激活。
2. 在内部和出口的 1×1 卷积里，按原 Concat 通道次序读取两个物理缓冲区。只改变地址计算，跨过通道边界时继续原来的 FP16 累加。model.19 入口同样直接读取 model.17 和 model.13 的结果，免去对跳连的单独复制。
3. model.11 的输入是 512×20×20，最近邻放大到 40×40 后与 512×40×40 的特征拼接，再做 1024→512 的投影。低分辨率部分先归约 512 个通道，把寄存器里的部分和复制给四个对应输出，各自继续累加高分辨率部分，最后做偏置与 SiLU。只允许 2 倍最近邻、asymmetric、floor、特定拼接次序和静态尺寸。额外消费者或形状不符会阻止改写。

**分块搜索。** [投影内核](../../../../tools/engine_plugins/projections/gemm.cuh)在 40×40 的四个 768→512 卷积上使用 64×256×32、每 warp 64×32、双缓冲。对 512+256 和 256+512 两种顺序各测试 18 个配置，固定输入和系数。按 7 轮、每轮 200 次的平均耗时取中位数，最佳均为 16 号。前者 41.99→36.18 µs，后者 41.43→36.21 µs。对照是本轮第一版插件的 64×128×32、每 warp 32×64、三级流水。两版都能用 25 个 64 行块完整覆盖 1,600 行。这里观察到的微测差异不能都归因于消除补齐。[512+256 记录](evidence/multiscale/join-512.json) · [256+512 记录](evidence/multiscale/join-256.json)

用[分块搜索脚本](../../../../tools/engine_plugins/sweep40.py)和 [CUDA 实现](../../../../tools/engine_plugins/projections/sweep40.cu)从源码重新编译复测，最佳配置仍为 16 号。[512+256](evidence/multiscale/sweep40-rebuild/results/join-512.json) 为 41.855→35.732 µs，[256+512](evidence/multiscale/sweep40-rebuild/results/join-256.json) 为 40.564→35.661 µs。两组各 18 个配置均与各自的 0 号输出逐位相同。脚本头部提供独立命令，对原生 TensorRT 的数值检查见第 5 节。

### 3.2 融合中间特征，保留旁路

model.2 的第一个 128→128 投影还要把输出送给外层旁路，因此不能直接删掉这次写回。它后面的两个 64→32 投影仅使用后 64 通道。[YoloFront](../../../../tools/engine_plugins/projections/front.cuh) 让同一个线程块算完两步。

- 每块负责 64 个像素，128 线程，48 KiB 动态共享内存。先保存完整 128 通道的结果，再让后半通道留在刚刚释放的共享内存区域。块内同步后，直接用这份特征算两臂的结果。三个输出均按原有顺序和布局写出。
- 保留完整旁路，只省去后半部分的再次全局加载。逻辑读取量减少 `25,600 × 64 × 2 = 3.2768 MB`。缓存命中时，真实的 DRAM 减少量可能更小。
- [第一批 18 个分块](evidence/multiscale/front/first.json)均通过比较，[复测 6 个配置](evidence/multiscale/front/r2.json)中 11 号从原来两核合计 64.76 µs 降到 52.99 µs。整图 CUPTI 在 bus 上对应 62.12→53.19 µs。

### 3.3 80×80 上的八个 3×3 卷积

[权重离线打包](../../../../tools/engine_plugins/fuse_mid.py)按 MMA 所需的通道块、空间位置和 lane 排列系数。[YoloMid](../../../../tools/engine_plugins/projections/mid.cu)先把含一圈边界的输入块载入共享内存，边界外零填充，再用寄存器中的权重计算。普通卷积用 16×16 的输出块，残差卷积用 16×8。每 warp 处理 32 个位置和 32 个输出通道，写回时每线程连续写 8 个 half。

| 代表层 | 原版 → 新版线程数/块 | 寄存器/线程 | 共享内存/块 | 微图 µs |
|---|---:|---:|---:|---:|
| [普通卷积](evidence/multiscale/mid/sweep15.json) | 128→512 | 208→71 | 60→40.5 KiB | 17.20→13.57 |
| [带残差卷积](evidence/multiscale/mid/sweep16.json) | 128→256 | 244→72 | 60→22.5 KiB | 19.33→15.66 |

两次未通过的实验解释了为何要核对中间特征。

- 先把一个卷积核位置的 64 个通道全部累加，再处理下一位置，会改变半精度归约顺序。两组微测的 0 号配置都失败。最终先处理前 32 个通道的九个空间位置，再对后 32 个通道做同样操作。
- 直接向插件传入重排后的 FP32 系数，交由 TensorRT 构建时转换，8 层中有 7 层累计出现 7,889 个中间输出差异。[失败记录](evidence/multiscale/mid/check.json)中包含各层误差。18 个系数位于两个可表示值的中点。打包时提前按本机原卷积的规则向远离零方向打破平局，再转回能精确保存它们的 FP32 常量，完成逐位回归。普通卷积的偏置相加后转 half，残差版保留 float 偏置和，最后一次 FMA 加跳连。

### 3.4 Softmax 从线程块缩到 warp

两层注意力的 Softmax 输入固定为 FP16 [1,4,400,400]。旧 tactic 为 `0x4c311f19c8424918`。每行 400 个元素，上一版每行分配 256 个线程。[上一轮硬件记录](evidence/projections/tail-bus.csv)中，K58 和 K113 的 barrier stall 指标约为 29%。它描述活跃 warp 的等待原因，不能直接乘以核耗时来估算收益。

[新版插件](../../../../tools/engine_plugins/projections/softmax400.cu)每个 warp 算一行，每个线程最多取 13 个数。一个线程块 64 线程，两行并行，800 个块覆盖所有行。用 warp shuffle 做最大值和归约，保留原算法中相距 256 列的配对、八组 32 列的相加顺序，以及最后八个部分和的顺序。用 FP32 求分母，分子先舍入到 half，乘近似倒数后再写 half。

直接换成常见的树状求和会产生少量不同的值，即使最后检测框不变也不予采用。[随机与线程数试验](evidence/multiscale/attention/check.log)后选用 64 线程。正式配对中，这一步让 P50 再降 20.26 µs。两处仍各一次启动，收益来自每次执行更快。

## 4. 计算量、补齐及硬件证据边界

上一版扩宽与复用后的矩阵工作量是 68.0587264 GFLOP，按乘加两次运算计。四组双路投影各少算 0.2097152 GFLOP。model.11 复用低分辨率部分，少算 `2 × (1,600 − 400) × 512 × 512 = 0.6291456 GFLOP`。新版合计约 **66.59072 GFLOP**。模型原始参数仍为 20,411,132 个，这里只计算卷积和矩阵乘，未将 Softmax、激活、排序、地址运算和复制折为 FLOP。

按[上轮本机 Roofline](roofline.md)的稠密 FP16 标称峰值 50.95 TFLOP/s，纯矩阵乘预算约 1.307 ms。按实测大 GEMM 的 45.324 TFLOP/s 则为 1.469 ms。这些是假定全部矩阵都能跑到同一峰值的参照，整张图不能据此直接推导可压缩的时间。用固定任务量 68.425728 GFLOP 除以整图 P50，等效吞吐从 25.67 升到 27.25 TFLOP/s。

**本轮没有采到新的 Nsight Compute 硬件计数器。** 当前进程的 NoNewPrivs 为 1，驱动保留 RmProfilingAdminOnly=1。终端提权受限，直接运行返回 ERR_NVGPUCTRPERM。[终端记录](evidence/multiscale/ncu-bus/capture.log) · [驱动记录](evidence/multiscale/ncu-direct/capture.log)。未修改驱动选项。本文没有声称测得新版的显存带宽、缓存命中率、实际占用率或 stall 比例。

另用 [cuobjdump 的实际插件反汇编](evidence/multiscale/tuned.sass.gz)与 CUPTI 的 grid、block 估算当前指令量。[离线脚本](../../../../tools/engine_profile/multiscale.py)逐个核按符号查找代码，检查 HMMA 区域内没有改变执行次数的跳转，统计展开的 HMMA.16816.F16 静态条数，再乘以启动的 warp 总数。普通/残差卷积的边界分支在首次 HMMA 前汇合。Softmax 不使用 HMMA。

| 第 2 节涉及的插件区域，共 20 组 | 条数 |
|---|---:|
| 旧版同一批对应位置的 Tensor 指令，上轮 NCU 实测 | 4,464,640 |
| 新版对应位置 HMMA，SASS 与启动配置推算 | 3,891,200 |
| 两种口径的差额 | 573,440 |
| 按逻辑算量减少 1.4680064 GFLOP 换算的差额 | 358,400 |
| 剩余差额，与旧版形状补齐吻合 | 215,040 |

一个例子是 model.6 出口的 768→512 投影。旧版计数为 344,064 条，按每条 4,096 FLOP 折算，对应 1,792 个位置。新版 25×2 个块，每块 8 个 warp，每 warp 768 条 HMMA，得到 307,200 条，对应 1,600 个位置。这里可以从计数和形状解释差距，但这些估计仍需新一轮硬件采集核实。原生 model.6/cv1 的 tactic 从 `0x91370b1d42b9a3f6` 换成 `0xae9b0ac640f8c135`，不在这 20 组之内。

## 5. 如何确认改写没有改变结果

### 5.1 整图对照

用原始 FP16 Engine 作为唯一精度基准。每张图在基准和候选上各执行两次，检查重复执行的一致性。随后按原顺序逐位比较完整的 FP32 [1,300,6] 输出，包含低于阈值的行，无需先给检测框排序或做 IoU 匹配。下表按每张图一份输出统计。

| 数据 | 图数 | FP32 值 | 不同的值 | 阈值 0.25 下的检测数，基准 / 新版 |
|---|---:|---:|---:|---:|
| [固定测试集](evidence/multiscale/validation/soft.json.gz) | 21 | 37,800 | 0 | 91 / 91 |
| [COCO128](evidence/multiscale/validation/soft-coco.json.gz) | 128 | 230,400 | 0 | 775 / 775 |
| 合计 | 149 | 268,200 | 0 | 866 / 866 |

三个阶段均通过这两组检查。坐标、类别、分数与行顺序全部一致，没有检测跨过阈值。中间版的记录也保留在 [branches 固定集](evidence/multiscale/validation/all.json.gz)、[branches COCO128](evidence/multiscale/validation/all-coco.json.gz)、[conv 固定集](evidence/multiscale/validation/full2.json.gz)和 [conv COCO128](evidence/multiscale/validation/full2-coco.json.gz)。这些检查只覆盖所测输入和当前软硬件组合，未评测完整 COCO 的 mAP。

### 5.2 中间张量对照

最后的 TopK 可能过滤掉存在误差的特征，所以还从图中单独截取各组输入和输出，使用实测插件库，在 TensorRT 中构建小图比较。固定随机种子 23，检查逐位差异和非有限数。四组共检查 **99,276,800 个 FP16 值**，全部通过。

| 测试 | 输入覆盖 | 检查值数 | 逐位差异 |
|---|---|---:|---:|
| [多尺度投影](evidence/multiscale/projections.json) | 15 处投影或分支，各 4 组 | 52,428,800 | 0 |
| [前段融合](evidence/multiscale/first.json) | 4 组，完整旁路与两路输出 | 19,660,800 | 0 |
| [中段卷积](evidence/multiscale/middle.json) | 8 处 3×3，各 4 组，含残差输入 | 13,107,200 | 0 |
| [Softmax](evidence/multiscale/softmax.json) | 22 组，输入缩放系数从 0 到 1,024 | 14,080,000 | 0 |

前段和中段以投影优化后的 `ptail.onnx` 为对照，8 个中段卷积都选中了原图的 tactic。多尺度投影从更早的 `narrow.onnx` 中截取原生卷积，按 `combined.layers.json` 校验算法名与 ID。这样可以覆盖已经在上一轮替换成插件的 model.4 出口。其余 14 处的参考卷积算法与上轮一致。

小图的布局约束可能影响 TensorRT 选型。第一次构建时 15 处中有 8 处选中预期算法。对另外 7 处用算法选择器指定原 ID [再次验证](evidence/multiscale/forced.json)，7 处均命中且输出逐位相同。上表不重复计入这 7 处。

## 6. 使用与复现

### 6.1 运行本机实测版

实测文件位于本机 `artifacts/yolo26m-fusion/selected/`，项目默认推理路径保持原样。从仓库根目录运行下面的命令。TensorRT 反序列化前需要加载同目录插件库。新旧插件有同名注册项，比较两个版本时分进程运行。

```bash
set -e
sel=artifacts/yolo26m-fusion/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
(cd "$sel" && sha256sum -c SHA256SUMS)
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
  --staticPlugins="$sel/libmultiscale.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=1200 --iterations=1000 --duration=0
```

[文件清单](evidence/multiscale/selected.sha256)中 Engine 为 `8ea7adea`，库为 `ce9d6f77`，对应[测速记录](evidence/multiscale/paired/inputs.json)里的 `engines/soft.engine` 与 `libtuned.so`。这份 [Engine 初次构建](evidence/multiscale/engines/soft.build.json)用的是 `lib64.so`。后续调整了 40×40 的计算分块，插件接口及序列化布局保持一致。正式测速和第 5 节验证均使用调优后的库。复测请以这对文件为准。

### 6.2 重新构建和对照原始 Engine

[构建脚本](../../../../tools/engine_plugins/build_multiscale.sh)读取早期的窄卷积 ONNX 及上一轮 timing cache。缺少这些中间产物时，可按[窄卷积](nsight-compute.md#72-从已选第三轮图重新构建)和[投影优化](projections.md)的构建过程生成并替换相应路径。需要 nvcc、TensorRT 8.6、ONNX、NumPy 及[整图校验工具](../../../../tools/engine_validation/README.md)。脚本使用 sm_86、FP16、1,024 MiB workspace、builderOptimizationLevel 3。每次指定新目录，最后一个参数可改为 `branches` 或 `conv` 复现中间版。

```bash
set -e
run=artifacts/reproduce-multiscale
sh tools/engine_plugins/build_multiscale.sh artifacts/yolo26m-roofline/narrow.onnx \
  artifacts/yolo26m-projections/engines/ptail.cache "$run" fused
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for tag in fixed coco; do
  images="$verify/fixtures"
  if [ "$tag" = coco ]; then images="$coco"; fi
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$run/optimized.engine" \
    --plugin "$run/libmultiscale.so" --output "$run/val-$tag"
done
```

实跑脚本后的[重建记录](evidence/multiscale/rebuild/optimized.build.json)中 Engine 为 `a7137f71`、库为 `5463bce7`，两份二进制哈希均与实测版不同。两版 ONNX 逐字节相同，[重建层清单](evidence/multiscale/rebuild/optimized.layers.json.gz)与[测速层清单](evidence/multiscale/engines/soft.layers.json.gz)也逐字节相同。重建版另行通过[固定集](evidence/multiscale/validation/rebuild.json.gz)和 [COCO128](evidence/multiscale/validation/rebuild-coco.json.gz) 的逐位检查。重建版的独立复测列在第 1 节第二张表。

### 6.3 单独复核中间结果

下面的例子使用实测版。TensorRT Python 模块在本机通过 `PYTHONPATH` 加载。脚本依赖上轮图和 Inspector 文件，输出路径必须是新文件。检查投影时需同时查看 `passed` 和 `all_tactics_match`，前者仅表示数值检查通过。

```bash
set -e
export PYTHONPATH=artifacts/yolo26m-sub3/pylib
p=.venv-export/bin/python
src=tools/engine_plugins
prev=artifacts/yolo26m-projections
base=artifacts/yolo26m-roofline
sel=artifacts/yolo26m-fusion/selected
lib="$sel/libmultiscale.so"
graph="$sel/optimized.onnx"
results=artifacts/recheck-multiscale
mkdir "$results"
"$p" "$src/check_front.py" "$prev/ptail.onnx" "$graph" "$lib" "$results/first.json"
"$p" "$src/check_narrow.py" --mid "$prev" "$graph" "$lib" "$results/middle.json"
"$p" "$src/check_softmax.py" "$lib" "$prev/engines/ptail.cache" "$results/softmax.json"
"$p" "$src/check_projection_graph.py" "$base/narrow.onnx" "$graph" "$lib" \
  "$results/projections.json" --cache "$base/narrow-base.cache" \
  --cases entry4 up40 join19 dual4 inner4 exit4 dual6 inner6 exit6 dual13 inner13 exit13 dual19 inner19 exit19
"$p" "$src/check_projection_graph.py" "$base/narrow.onnx" "$graph" "$lib" \
  "$results/forced.json" --cache "$base/narrow-base.cache" --force-tactic \
  --cases up40 join19 exit4 inner6 exit6 inner13 inner19
```

### 6.4 同机测速与离线复核

下面是只比较前后两版的简化命令。正式实验按 previous、branches、conv、fused 的顺序传入四版，执行顺序由脚本平衡。独立长测仅使用最终版。运行前应停掉其他 GPU 负载。

```bash
set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
old=artifacts/yolo26m-projections/selected
sel=artifacts/yolo26m-fusion/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
dest=artifacts/reproduce-multiscale-paired
python3 "$exp/bench.py" --engine previous "$old/optimized.engine" --engine fused "$sel/optimized.engine" \
  --plugin previous "$old/libprojections.so" --plugin fused "$sel/libmultiscale.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" --iterations 1000 --warmup-ms 1200 --output "$dest"
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
  --staticPlugins="$sel/libmultiscale.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=2000 --iterations=10000 \
  --duration=0 --exportTimes="$dest/long.json"
```

复核实验记录无需 GPU。[计时复核脚本](../../../../tools/engine_profile/check_timings.py)按每次迭代的 GPU 时间重算各分位数、同轮配对差异、超时次数和图/秒，并和归档结果交叉检查。逐核脚本读取 CUPTI 轨迹、旧硬件计数和新版反汇编。复算得到的两张逐核表与归档文件逐字节一致。

```bash
set -e
evidence=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence
(cd "$evidence/multiscale" && sha256sum -c SHA256SUMS)
python3 tools/engine_profile/check_timings.py "$evidence/multiscale"
tmp=$(mktemp -d)
python3 tools/engine_profile/multiscale.py "$evidence/multiscale" "$evidence/projections" "$tmp/groups.csv" --ranking "$tmp/ranking.csv"
cmp "$tmp/groups.csv" "$evidence/multiscale/groups.csv"
cmp "$tmp/ranking.csv" "$evidence/multiscale/ranking.csv"
```

四版复测采用下列顺序和预热设置。这里用第 6.2 节构建产物作为重建版。

```bash
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
old=artifacts/yolo26m-projections/selected
sel=artifacts/yolo26m-fusion/selected
run=artifacts/reproduce-multiscale
inputs=artifacts/grouped-topk-IAqxawtr/inputs
python3 "$exp/bench.py" --engine original weights/yolo26m.fp16.engine --engine previous "$old/optimized.engine" \
  --engine fused "$sel/optimized.engine" --engine rebuild "$run/optimized.engine" \
  --plugin previous "$old/libprojections.so" --plugin fused "$sel/libmultiscale.so" \
  --plugin rebuild "$run/libmultiscale.so" --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
  --iterations 600 --warmup-ms 800 --output artifacts/reproduce-multiscale-confirm
```

### 6.5 硬件计数器可用时的补测

未来在能读取性能计数器的环境中，可用[采集脚本](../../../../tools/engine_profile/capture_ncu.py)抓取新版 143 次调用。先对齐核符号与启动配置，再核对 HMMA 估算、DRAM 和 L2 字节数、每 SM 活跃 warp 以及 barrier、long scoreboard 等等待原因。优先看 K9、K10、K18 和 K19，再复核本轮的 K12、K13–16、K51、K61、K71–74 和 K97。对照第 2 节分组表，区分省掉的工作量、同一工作量执行更快和单纯的计时波动。采集期间存在 replay 开销，延迟仍用第 6.4 节的独立测试。

```bash
sel=artifacts/yolo26m-fusion/selected
python3 tools/engine_profile/capture_ncu.py artifacts/yolo26m-roofline/kernel_trace \
  "$sel/optimized.engine" artifacts/grouped-topk-IAqxawtr/inputs/bus.bin \
  "$sel/libmultiscale.so" artifacts/recheck-multiscale-ncu --expected 143
```
