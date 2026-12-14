# YOLO26m 纯推理优化：从两个出口投影到 2.4 ms

2026-12-14 · RTX 3060 12 GB · CUDA 11.8 · TensorRT 8.6.1.6 · 静态 FP16 · Batch 1 · 640 × 640

**推荐版纯推理 P50 为 2.35620 ms，P99 为 2.38672 ms。** 直接交替对照中，上轮基线为 2.50684 ms，P50 缩短 150.64 µs（6.01%）。149 张图片的 268,200 个有序输出值与最初的 FP16 Engine 逐位相同。

只优化指定的 model.2 和 model.4 出口投影时，P50 为 2.48315 ms。要进入 2.4 ms 内，还需要优化金字塔投影、3×3 卷积和注意力。三组正式实验中，推荐版共 26,000 次，28 次达到或超过 2.4 ms，最慢 2.44116 ms。**整批 P50 和 P99 达标，仍有个别帧超时。**

[直接对照](#43-推荐版与上轮基线直接比较) · [使用与复现](#6-使用与复现) · [上轮基线](multiscale.md) · [逐轮计时](evidence/pipeline/paired/runs.csv) · [逐核分组](evidence/pipeline/regions.csv) · [新版核排名](evidence/pipeline/ranking.csv) · [构建脚本](../../../../tools/engine_plugins/build_pipeline.sh)

## 1. 先回答两个出口能省多少时间

测速基线是上轮选定的 `8ea7adea` Engine 与 `ce9d6f77` 库，本轮与候选交替重测。精度基准始终是最初的 `weights/yolo26m.fp16.engine`（`b7cd6ed8`）。保持 FP32 输入、640×640 分辨率、网络权重含义、输出形状与排序规则不变。未改动前后处理、置信度阈值或 TopK 数量。

| 每版 8,000 次 | GPU 调用/帧 | P50 ms | P95 ms | P99 ms | 最慢 ms | ≥2.4 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous，上轮实测组合 | 143 | 2.51270 | 2.53223 | 2.54053 | 2.58667 | 8,000 | 398.30 |
| tiles，仅替换两个出口的内核分块 | 143 | 2.49121 | 2.51392 | 2.52307 | 2.53442 | 8,000 | 401.10 |
| exits，再合并 model.2 内外投影 | 142 | 2.48315 | 2.50879 | 2.51587 | 2.52515 | 8,000 | 402.50 |
| **final，再优化金字塔、3×3、注意力和分类投影** | **136** | **2.36951** | **2.39209** | **2.40027** | **2.40845** | **91** | **422.05** |

两层分块控制组直接复用上一版序列化 Engine，只换插件库。将分块与相邻投影融合两步合计，P50 减少 **29.55 µs（1.18%）**。继续优化图中其他位置后再减少 **113.64 µs**。这一阶段的组合版命名为 `final`，后续的 `joins` 在第 4 节单独对照。按同图同轮做差，分块、相邻融合和其余改动各自的节省中位数为 19.47、6.59、115.66 µs。分块和其余改动每对都更快，融合这一步有 7/8 对更快，第一轮 bus 慢了 5.13 µs。第一轮组合版相对上轮每对均更快，范围为 130.12–152.59 µs。合并样本后求 P50 与逐对求差再取中位数的定义不同。

**第一轮组合版的边界。** final 在这组正式测试里 7,909/8,000 次低于 2.4 ms，约 98.86%。随后仅用 bus 预热 2 秒，连续测 10,000 次。P50 为 2.39307 ms，P95 为 2.40234 ms，P99 为 2.40625 ms，最慢 2.41455 ms，1,460 次达到或超过 2.4 ms。首千次与末千次的 P50 从 2.38281 升到 2.39844 ms，末段余量只有 1.56 µs。连续负载下的中位数达标，若约束是 P99 或每一帧都小于 2.4 ms，仍有差距。

**测量口径。** [bench.py](bench.py) 对固定 bus 和 zidane 输入各测四轮，四个版本均衡轮换出场顺序。每进程预热 1,200 ms，正式计 1,000 次，单流、CUDA Graph、输入常驻 GPU。取 trtexec GPU Compute Time，所有计时的 H2D/D2H 都为零。剔除构建、反序列化、预热、主机提交和图像处理。P50 取中位数，P95/P99 取升序中下标 `round((n−1)×p)` 的值。吞吐用样本数除以正式测量的 host wall time 之和。两图反复测试刻画这台机器的稳态表现，不能据此承诺其他场景的最坏延迟。

未锁频，正式对照观察到 49–74°C。利用率 ≥90% 时上轮和第一轮组合版的 SM 频率中位数分别为 1,837 与 1,830 MHz。各版使用相同驱动与运行库。TensorRT 有链接 cuDNN 8.9.0、实际载入 8.2.1 的警告。测温粒度不足以解释某一帧的延迟，温度和频率只作为实验条件。

[二进制与输入哈希](evidence/pipeline/paired/inputs.json) · [3.2 万次原始时间](evidence/pipeline/paired/compute.csv.gz) · [配对差值](evidence/pipeline/paired/stats.json) · [命令与遥测](evidence/pipeline/paired/results.json.gz) · [吞吐分母](evidence/pipeline/paired/host-seconds.json) · [长测时间](evidence/pipeline/long.json.gz) · [长测日志](evidence/pipeline/long.log.gz) · [复算结果](evidence/pipeline/budget.json)

## 2. 出口的算量、访存和分块

下文 K 编号从 1 开始，默认指上轮 143 次调用。相同符号在模型多个位置执行时，按出现位置分开计。先看原始 1×1 卷积，两组输入各自存放，沿通道逻辑拼接。

| 位置 | 矩阵形状 M×N×K | 算量 | FP16 特征读写下限 | 上轮 bus 逐核中位数 |
|---|---|---:|---:|---:|
| K9，model.2/cv2 | 25,600×256×(128+64) | 2.5165824 GFLOP | 22.9376 MB | 97.160 µs |
| K18，model.4/cv2 | 6,400×512×(256+128) | 2.5165824 GFLOP | 11.4688 MB | 80.342 µs |

算量按 `2 × M × N × K`，特征量按 `2 × M × (K + N)`，MB 用十进制，未计权重、偏置、重复加载和缓存。两层共 5.0331648 GFLOP。套用[本机标称稠密 FP16 峰值](model-cost.md) 50.95 TFLOP/s，矩阵乘约需 98.79 µs。即使按该峰值估算，从约 177 µs 中也只差约 78 µs，小于本轮要节省的 112.70 µs。这个比较用于确定实验范围，实际频率与特征访存会改变所需时间。

bus 轨迹里，单换分块后 K9 从 97.160 降到 88.408 µs，K18 从 80.342 降到 70.886 µs。原 K8 独占 18.498 µs，与 K9 合并后，应按原来两次调用的总和 115.658 µs 和融合后的 98.135 µs 比较。只比较 K9 和合并后的单核会漏掉内层投影的成本。[基线轨迹](evidence/pipeline/base-bus.tsv.gz) · [只换分块](evidence/pipeline/tiles-bus.tsv.gz) · [合并后](evidence/pipeline/exits-bus.tsv.gz)

### 2.1 单层搜索

[CUDA 配置](../../../../tools/engine_plugins/projections/sweep_exits.cu)与[测试程序](../../../../tools/engine_plugins/sweep_exits.py)按两个 split 分别编译。固定种子 23，使用相同的随机 FP16 输入与权重。每种分块先和 0 号做逐位对照，检查非有限值，再以 CUDA Event 计时。预热 10 次，5 轮，每轮每配置 60 次，轮转顺序，取轮平均耗时的中位数。

| 单位 µs | 首轮 0 → 24 | 从源码复测 0 → 24 | 数值通过 |
|---|---:|---:|---:|
| K9 | [92.599 → 85.544](evidence/pipeline/tiles128/join-128.json) | [92.809 → 85.845](evidence/pipeline/neck/exits/all128/join-128.json) | 165/165 |
| K18 | [77.171 → 68.659](evidence/pipeline/tiles256b/join-256.json) | [77.647 → 68.966](evidence/pipeline/neck/exits/all256/join-256.json) | 161/165 |

两次搜索的最优配置都是 24。K18 的 114、115、142、143 返回 CUDA 701，线程块资源不足，未参加计时或精度排名。微测使用相同数据，权重缓存状态和完整 Engine 不同。实际收益以第 1 节为准。

### 2.2 为什么分块能加速

[投影内核](../../../../tools/engine_plugins/projections/gemm.cuh)仍按 32 个通道一段，用双缓冲和 FP16 Tensor Core 累加。内核沿 M 轴一次覆盖更多像素，让一个线程块中装入的权重被更多行复用。K9 和 K18 在两个版本里都完整覆盖空间位置，无补齐行。

| 资源 | 0 号 | 24 号 |
|---|---:|---:|
| 线程块 M×N×K | 64×256×32 | 128×256×32 |
| 每 warp 的 M×N | 32×64 | 64×128 |
| 每块线程 | 256 | 128 |
| K9 / K18 块数 | 400 / 200 | 200 / 100 |
| 每块动态共享内存 | 40 KiB | 48 KiB |
| 每线程寄存器 | 108 | 255 |

K9 每个块读取 192×256×2 字节权重，按块请求量从 39.32 降到 19.66 MB。K18 每块对应 384×256×2 字节，从 39.32 降到 19.66 MB。这里按 CTA 的加载指令计算，不等于真实 DRAM 流量。以 K9 为例，展开的 HMMA 指令从每 warp 192 条增至 768 条，但 warp 数从 3,200 降到 800，总数均为 614,400。K18 的总数也保持不变。

代价是寄存器压力增大。反汇编在新版本中各发现一条 LDL 和一条 STL，资源表显示栈帧 8 字节。此次选择以完整计时为依据。当前执行环境仍限制 GPU 性能计数器，本轮用 CUPTI 记录时间与资源，用 cuobjdump 读静态指令，没有新的 Nsight Compute 带宽、占用率或等待比例。不能据此断言消除了显存等待。

[资源与静态指令表](evidence/pipeline/instructions.csv) · [原插件](evidence/pipeline/previous.sass.gz) · [分块插件](evidence/pipeline/tiles.sass.gz) · [第一轮组合插件](evidence/pipeline/final.sass.gz)

### 2.3 将两次投影合为一个线程块内的流水线

model.2 的内层投影把两路各 32 通道的输入变成 64 通道。出口投影先读 128 通道旁路，再读刚才的 64 通道。两者之间没有其他消费者，因而可以让中间结果留在共享内存中。[图改写](../../../../tools/engine_plugins/fuse_pipeline.py)检查生产者、通道顺序、系数长度及额外消费者，匹配后替换为 [YoloExit160](../../../../tools/engine_plugins/projections/exit160.cu)。

1. 启动 400 个线程块，每块 256 个线程覆盖 64 个像素。两块 20 KiB 的共享内存交替用于出口的 32 通道计算。剩余 8 KiB 保存 64×64 个 half 中间值。
2. 暂借第二个缓冲区装入内层的两路特征和权重，同时异步加载出口的第一块 128 通道旁路数据。每个 warp 先算内层投影，保持偏置和 SiLU 的 FP16 舍入点。
3. 将激活结果按 32 通道组写入那 8 KiB，块内同步后归还借用的缓冲区。沿 K 轴做六段累加，先四段旁路，再两段共享特征。只把最终 256 通道输出写回全局内存。

这一处省去 `25,600 × 64 × 2 × 2 = 6,553,600` 字节的逻辑中间结果读写与一次 kernel 启动。这里的融合配置与独立 24 号不同。融合后使用 64×256 线程块分块、32×64 warp 分块，实测每线程 80 个寄存器。

**为何 model.4 没有照搬。** 对 model.2 先后试验了 [69](evidence/pipeline/cbench64/join-128.json) 和 [76](evidence/pipeline/xbench64/join-128.json) 个候选。第一批 1 号从两核 117.041 降到 97.024 µs。model.4 的中间通道由 64 增加至 128，出口宽度从 256 增加至 512。若仅计算一半出口通道，两块会重复计算内层特征。若一块覆盖全部通道，寄存器和共享内存要求又会上升。[第一批 60 个](evidence/pipeline/cbench128/join-256.json)最快为 92.570 µs，对照 91.494 µs。[第二批 39 个](evidence/pipeline/xbench128/join-256.json)最快 97.343 µs，对照 90.043 µs。因而保留 model.4 内外分开的计算方式，仅对出口使用 24 号。这两批 0 号都是上轮两个未调优的独立核。

## 3. 其余时间从哪里省下来

在相同输入上另行采集 CUPTI 轨迹，每个版本和每张图均为 64 次单流 CUDA Graph 重放。按调用顺序检查每帧的 kernel 符号、grid、block、寄存器数和共享内存，核对没有数据传输。以下统计是各核中位数的和，跟踪可能扰动耗时。各处节省不能直接相加代替独立测速的整图 P50。

| 上轮编号与区域 | bus 上轮 → final，µs | zidane 上轮 → final，µs |
|---|---:|---:|
| K8+9，model.2 内层和出口 | 115.658 → 99.624 | 113.928 → 99.431 |
| K18，model.4 出口 | 80.342 → 70.982 | 77.237 → 70.725 |
| K11、76，另外两处投影 | 71.750 → 64.534 | 69.653 → 64.388 |
| K22–25、63–66、80–83，12 个 3×3 卷积 | 207.185 → 171.055 | 197.311 → 170.347 |
| K46–47、53–54、58–59、89–90、99–100、104–105，注意力边界 | 45.652 → 12.865 | 43.988 → 12.768 |
| K61、69，放大与融合投影 | 124.363 → 97.256 | 120.600 → 97.174 |
| K128、130，分类分支投影 | 72.950 → 55.668 | 69.989 → 55.700 |

依据两份轨迹，12 个 3×3 卷积合计减少约 27–36 µs，注意力边界减少约 31–33 µs，两处放大投影减少约 23–27 µs。这三组解释了两个指定出口以外的大部分收益。逐个核的位置、独立分块和只做出口融合的对照列在[逐核分组](evidence/pipeline/regions.csv)。

### 3.1 特征金字塔与分类投影

- K11 的 256→256 和 K76 的 384→256 投影也适合 128×256 的分块。另一次独立枚举里这个形状的编号为 18。[K11](evidence/pipeline/m11/join-256.json) 29.852→27.045 µs，[K76](evidence/pipeline/m76/join-256.json) 39.151→35.942 µs。每层另外有四个资源超限的候选被跳过。
- 分类分支 K128、K130 同为 80×80 上的 256→256。复用这份专用 1×1 卷积和 SiLU，实现于 Engine 内部。保留分类输出、坐标解码、排序和所有检测行。
- K61、K69 都复用上轮最近邻放大前的部分和。K61 的输入为 20×20 与 40×40，K69 为 40×40 与 80×80。K61 用 128×256、四级流水，K69 用 256×256、双缓冲，二者的 warp 分块都是 64×64。四个种子的微测中位数分别为 46.14→34.86 µs 和 74.67→61.70 µs。用编入仓库的代码再次与旧内核对比，[K61](evidence/pipeline/neck/check61.json) 为 47.959→36.255 µs，[K69](evidence/pipeline/neck/check69.json) 为 74.788→62.094 µs。
- K61 从 25×64 行变为 13×128 行，末块有 64 行越过有效区间。将越界加载映射至块内或图内的有效地址，丢弃对应写回。实际多算了 4% 的位置，单块覆盖的像素和输出通道更多。K69 恰好覆盖 6,400 行。边界代码见 [gemm.cuh](../../../../tools/engine_plugins/projections/gemm.cuh)。

### 3.2 12 个 40×40 的 3×3 卷积

model.6、13、19 各四个 128→128 卷积，包括六个带残差加法的卷积。[离线打包](../../../../tools/engine_plugins/fuse_wide.py)按 32 通道一组、九个空间位置的次序安排系数。每 16 个输出通道做一次重排，使每线程的四个 half 可以合成一个 8 字节写入。计算按原顺序读系数，避免改变 FP16 累加的舍入。

[YoloWidePacked](../../../../tools/engine_plugins/projections/wide.cu) 每块覆盖 8×8 输出位置，缓存带一圈边界的 10×10×128 个 half，占 25 KiB，边界外补零。共 5×5 块，每块 512 线程，每 warp 算 32 个位置和 16 个通道。权重进入寄存器，输入经 ldmatrix 进入 Tensor Core。普通卷积加偏置后舍入到 half 再算激活，残差版保留 float 偏置和，用末次 FMA 加跳连。

代表性微图中，[普通卷积](evidence/pipeline/mid128/packed22.json) 17.042→13.569 µs，[残差卷积](evidence/pipeline/mid128/packed23.json) 18.046→14.751 µs。卷积数学工作量没有改变。

### 3.3 两个注意力模块

[改写脚本](../../../../tools/engine_plugins/fuse_attention.py)和[三个操作](../../../../tools/engine_plugins/projections/attention.cu)处理 model.10 和 model.22 的边界。

1. 从 512 通道 HWC8 特征中只提取参与注意力的后 256 通道，保留原始缓冲区给末端拼接使用。
2. 位置编码卷积把 NCHW 的残差在共享内存内重排。每个线程块处理 4×4 个像素、32 通道。以 half2 按顺序做九次卷积 FMA，再加残差，最后加偏置。用一次调用完成之前的格式转换和卷积相加。
3. 在出口，model.10 从原特征取前 256 通道，model.22 使用原来的全部 512 通道，各自再追加变换后的 256 通道。两处输出宽度不同，不能统一截成 512 通道。

新版 ONNX 节点从 347 降到 309，普通 Conv 从 63 降到 47。Inspector 中 Reformat 从 11 降到 1，包含常量在内的总记录从 178 增至 187。实际 GPU 调用从 143 降到 136，其中一次来自 model.2，六次来自注意力。层清单的条目数、计算量与内核启动数是不同的指标。[上轮层清单](evidence/multiscale/engines/soft.layers.json.gz) · [本轮层清单](evidence/pipeline/variants/final.layers.json.gz)

## 4. 给 2.4 ms 多留一点余量

第一轮长测中 14.6% 的请求达到或超过 2.4 ms。因此继续找能复用同一实现的投影，在 **同一个 `a5b49fb6` Engine** 上只更换动态库。下文 `final` 表示第一轮组合版，`joins` 为新增四处投影分块的推荐版。两者 ONNX、TensorRT tactic、权重与调用次数相同。实验没有调整显卡功耗、频率或风扇。

### 4.1 四个 40×40 的双输入投影

model.6、13、19 的出口和 model.19 的入口都是 768→512 的 1×1 卷积。三个出口读取 512+256 通道，入口读取 256+512 通道。对两种通道顺序分别[枚举 87 个配置](../../../../tools/engine_plugins/projections/sweep40.cu)。每个布局独立使用种子 23 和同一组随机 FP16 系数与输入，先以 NaN 填输出缓冲区，逐位检查后再计时。每种预热 10 次，7 轮，每轮每配置 140 次。

| 输入分割 | 0 号 µs | 25 号 µs | 可运行且逐位一致 |
|---|---:|---:|---:|
| [512+256](evidence/pipeline/pad512/join-512.json) | 37.439 | 33.543 | 78/87 |
| [256+512](evidence/pipeline/pad256/join-256.json) | 37.288 | 33.573 | 78/87 |

两个布局的 61、64–67、72–75 号均因 CUDA 701 跳过。0 号是上轮 40×40 搜索的 16 号，25 号在两个布局中均最快。

- **分块与资源。** 线程块从 64×256 改为 128×128，warp 从 64×32 改为 32×64。每块 256 线程、K 步长 32、双缓冲。每块动态共享内存从 40 降至 32 KiB，寄存器从每线程 96 增至 100。每个 warp 静态 HMMA 数仍是 768，未发现 LDL 或 STL。[调度代码](../../../../tools/engine_plugins/projections/plugins.cu) · [插件反汇编](evidence/pipeline/joins.sass.gz)
- **尾块。** 1,600 个像素用 13 组各 128 行覆盖，最后一组有 64 行无效。无效行加载本块第一行，照常参与同步，在写回前按原始像素编号屏蔽。网格由 25×2 变成 13×4。多执行 4% 的行，但同一块的每份权重可供两倍的行数使用。
- **代价。** 每核按块计算的权重请求量从 `25×768×512×2` 降至 `13×768×512×2` 字节。输入特征请求量则因输出通道分块增多而上升。两项合计约从 24.58 降到 20.45 MB，不含偏置和输出。这是逻辑加载量估算。真实 L2 命中与 DRAM 流量还需硬件计数器确认。

| 上轮编号 → 本轮编号 | 位置 | bus，final → joins µs | zidane，final → joins µs |
|---|---|---:|---:|
| K27 → K26 | model.6/cv2 | 36.675 → 32.002 | 36.259 → 33.794 |
| K68 → K64 | model.13/cv2 | 36.483 → 32.002 | 36.322 → 33.874 |
| K78 → K74 | model.19/cv1 | 36.435 → 31.906 | 36.195 → 33.602 |
| K85 → K81 | model.19/cv2 | 36.547 → 32.098 | 36.290 → 33.875 |

[跟踪结果](evidence/pipeline/join-regions.csv)中，其余 132 次调用的内核符号、网格、线程数、寄存器和共享内存均未发生变化。两图各有 64 帧，跟踪单独运行。整图净收益以交替对照为准。

### 4.2 只换库的配对复测与长测

| 版本 | 次数 | P50 ms | P95 ms | P99 ms | 最慢 ms | ≥2.4 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| final，第一轮组合插件 | 8,000 | 2.35840 | 2.37769 | 2.38501 | 2.41455 | 8 | 424.12 |
| **joins，推荐插件** | **8,000** | **2.35010** | **2.37354** | **2.37878** | **2.39600** | **0** | **425.59** |
| joins，bus 连续长测 | 10,000 | 2.37598 | 2.38477 | 2.38867 | 2.39453 | 0 | — |

这组实验里换库减少 8.30 µs，逐对节省的中位数为 9.21 µs，8 对中有 7 对更快，第 2 轮 zidane 慢了 0.98 µs。温度范围 48–72°C，两组在高负载时的 SM 频率中位数都是 1,845 MHz。相同的 final 版在第 1 节和本节分别测出 2.36951 和 2.35840 ms。因此不把跨批次的全部差值归于某个优化。

另用 bus 预热 2 秒，单进程连续运行 10,000 次。首千次和末千次的 P50 分别为 2.36255 和 2.37891 ms。长测的最慢一次离目标还有 5.47 µs。该次连续负载持续约 24 秒，对更长时段、冷启动、后台 GPU 竞争或另一台机器无法给出逐帧保证。

[清单](evidence/pipeline/confirm/inputs.json) · [配对统计](evidence/pipeline/confirm/stats.json) · [逐轮结果](evidence/pipeline/confirm/runs.csv) · [逐次计时](evidence/pipeline/confirm/compute.csv.gz) · [复算结果](evidence/pipeline/confirm.json) · [长测原始时间](evidence/pipeline/endurance.json.gz) · [长测日志](evidence/pipeline/endurance.log.gz)

### 4.3 推荐版与上轮基线直接比较

这组复测专门比较上轮选用的 Engine 和推荐组合。相同输入、同一轮次各测 1,000 次，每版合计 8,000 次。双版本轮流先启动。该组温度范围 54–72°C，利用率至少 90% 时，两版 SM 频率中位数均为 1,837 MHz。

| 直接配对 | P50 ms | P95 ms | P99 ms | 最慢 ms | ≥2.4 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|
| previous，上轮基线 | 2.50684 | 2.52625 | 2.53540 | 2.57031 | 8,000 | 398.53 |
| **joins，推荐版** | **2.35620** | **2.37781** | **2.38672** | **2.44116** | **28** | **423.97** |

P50 下降 150.64 µs（6.01%），P99 下降 148.68 µs。按同图同轮的 P50 计算，8 对全部更快，配对节省范围 147.22–155.52 µs，中位数 151.49 µs。这一组有共同的起点和终点，作为本轮速度结论。

**超时集中在一次短暂的波动中。** 第 3 轮 zidane 的第 81–105、110、111、113 次达到或超过 2.4 ms。最慢是第 83 次，2.44116 ms。这一轮单独看 P99 为 2.42578 ms，另 7 轮没有越线。首末越线样本相隔约 80 ms，测量窗口内无 H2D 或 D2H。遥测采样无法解析这个时间段内的具体原因，也没有同时采集硬件计数器。全部 28 次保留在统计里。

两组各 8,000 次的交替对照和单次 10,000 次长测中，推荐组合合计 25,972/26,000 次低于 2.4 ms，占 99.89%。这里仅汇总达标次数，各组的分位数独立计算。按整批 P50、P99 验收均达标，按每次调用或每轮 P99 验收仍有差距。

[同批对比](evidence/pipeline/direct.json) · [输入与二进制](evidence/pipeline/direct/inputs.json) · [配对差值](evidence/pipeline/direct/stats.json) · [逐轮结果](evidence/pipeline/direct/runs.csv) · [逐次计时](evidence/pipeline/direct/compute.csv.gz) · [异常轮完整时间线](evidence/pipeline/direct/3-zidane-joins.json.gz) · [命令与遥测](evidence/pipeline/direct/results.json.gz) · [吞吐分母](evidence/pipeline/direct/host-seconds.json)

### 4.4 新的瓶颈

根据[推荐版 136 次调用的排名](evidence/pipeline/ranking.csv)，当前耗时前两位是 **model.3、model.5 的 3×3 步长 2 卷积**。在新版轨迹中它们恰好是 K9、K18，分别对应上轮 K10、K19。不要与本次要优化的旧 K9、K18 混淆。

| 本轮 K 编号 | 位置 | bus µs | zidane µs |
|---|---|---:|---:|
| 9 | model.3，256→256 下采样 | 177.579 | 187.516 |
| 18 | model.5，512→512 下采样 | 166.971 | 176.923 |
| 2 | model.1，下采样 | 111.687 | 117.112 |
| 8 | model.2 内外投影融合，原 K8+9 | 96.582 | 98.807 |
| 17 | model.4 出口投影，原 K18 | 67.348 | 70.245 |

前两项合计占逐核中位数总和的 14.93% 和 15.18%。如果将二者各缩短 5%，按当前耗时估算约有 17–18 µs 的空间。这是目标测算，尚未实测。下一步适合先核对这两项的 Tensor Core 活跃度、访存与等待，再决定是否替换 TensorRT 的卷积实现。

## 5. 输出一致性

**整图验证。** 两个 Engine 每个输入各执行两次，检查重复执行一致性。对同一 FP32 输入逐位比较 `[1,300,6]`，保留原始行顺序，不做分数容差、检测框匹配或重排。再用 0.25 阈值检查类别、分数、映射回原图后的框和顺序。所有比较都以初始 FP16 Engine 为对照。

| 推荐版输入集 | 图片 | 原始 FP32 值 | 位模式不同的值 | 阈值跨越 | 一致检测数 |
|---|---:|---:|---:|---:|---:|
| [固定样例和合成输入](evidence/pipeline/validation/joins-fixed.json.gz) | 21 | 37,800 | 0 | 0 | 91 |
| [COCO128](evidence/pipeline/validation/joins-coco.json.gz) | 128 | 230,400 | 0 | 0 | 775 |
| **总计** | **149** | **268,200** | **0** | **0** | **866** |

坐标、分数、类别各列最大绝对误差均为 0。对照组 [tiles](evidence/pipeline/validation/tiles-coco.json.gz)、[exits](evidence/pipeline/validation/exits-coco.json.gz) 和 [final](evidence/pipeline/validation/final-coco.json.gz) 也分别通过同样的 149 张回归。测试没有覆盖全部可能的输入，也没有重算 COCO val2017 的 mAP。

**拆图验证。** 为避免检测头掩盖中间值差异，另对随机 FP16 特征进行比较。前四项在第一轮组合插件上验证，最后一项在推荐插件上验证。两库变更位置由第 4 节的轨迹核对。每项的输出位差异和非有限值对均为零。

| 对照范围 | 每处样本数 | 检查的 FP16 值 |
|---|---:|---:|
| [model.2 独立双投影与融合投影](evidence/pipeline/check/check_front.json) | 4 | 26,214,400 |
| [model.4 入口和出口、两处放大投影、model.16 出口、两处分类投影](evidence/pipeline/check/projections.json) | 4 | 49,152,000 |
| [12 个 3×3 卷积](evidence/pipeline/check/check_wide.json) | 4 | 9,830,400 |
| [两个注意力模块的 6 个位置](evidence/pipeline/check/check_attention.json) | 8 | 7,372,800 |
| [新增的 4 个 40×40 投影](evidence/pipeline/check/joins.json) | 4 | 13,107,200 |

model.2 比较的是同一库内两次独立投影和一次融合调用。其余 7+4 个投影子图以原始卷积链为参考，核对所选 TensorRT tactic 与目标记录一致。完整精度结论以原始 Engine 的逐图验证为准。

## 6. 使用与复现

本轮的文件独立放在 `artifacts/yolo26m-pipeline/`，未替换项目默认 Engine 或启动配置。已测组合位于 `selected/`，其中 Engine 的哈希以 `a5b49fb6` 开头，插件以 `ff19f536` 开头。第一轮组合保留在 `first-selected/`，使用同一 Engine 和 `b4929eea` 插件。[推荐组合校验值](evidence/pipeline/selected.sha256) · [第一轮组合校验值](evidence/pipeline/first-selected.sha256)

### 6.1 加载实测版

在仓库根目录运行，要求本机已准备好模型、插件与固定输入。**先加载配套的 libpipeline.so 再反序列化 Engine**。多个版本共用相同插件注册名，每次对照均使用独立进程。

```bash
sel=artifacts/yolo26m-pipeline/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
base=artifacts/yolo26m-fusion/selected
(cd "$sel" && sha256sum -c SHA256SUMS)
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
    --staticPlugins="$sel/libpipeline.so" --loadInputs=images:"$inputs/bus.bin" \
    --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=1200 \
    --iterations=1000 --duration=0
```

单次运行只用于确认能加载。以下命令复测上轮与推荐版的交替对照，输出目录必须是新目录。长测使用同样的 trtexec 命令，把预热改成 2,000 ms、次数改成 10,000，加上 `--exportTimes=times.json` 保留逐次数据。

```bash
python3 "$exp/bench.py" \
    --engine previous "$base/optimized.engine" --plugin previous "$base/libmultiscale.so" \
    --engine joins "$sel/optimized.engine" --plugin joins "$sel/libpipeline.so" \
    --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" \
    --iterations 1000 --warmup-ms 1200 --output artifacts/recheck-pipeline
```

### 6.2 从上轮图构建

[构建脚本](../../../../tools/engine_plugins/build_pipeline.sh)读取上轮改写后的 ONNX 和 timing cache。FP16，1,024 MiB workspace，builder optimization level 3，详细 Inspector。输出目录必须尚不存在。这里只为静态 640×640、Batch 1、sm_86 的 YOLO26m 改写。对其他模型、尺寸或 GPU 应重新检查形状和数值。

```bash
sh tools/engine_plugins/build_pipeline.sh "$base" artifacts/reproduce-pipeline joins
```

- `tiles` 复用上轮 Engine，只给两个出口换分块。`exits` 再把 model.2 两个投影合并。
- `separate` 构建新的 3×3、注意力和金字塔组合，保留 model.2 的两次投影。`joined` 再将它们合一。
- `final` 继续替换两处分类投影。`joins` 是本脚本的默认选项，在相同 ONNX 上新增四处 40×40 投影优化。单层搜索的完整编译和执行命令见 [sweep_exits.py](../../../../tools/engine_plugins/sweep_exits.py) 与 [sweep40.py](../../../../tools/engine_plugins/sweep40.py)。

对 final 和 joins 分别做了一次干净重建。与实测版逐字节比较，两次生成的 ONNX 和 Inspector 层清单均一致，Engine、timing cache 和插件二进制哈希有差别。本次报告的速度对应保留的实测文件。重新构建后的 joins 组合是 `93abe74e` 和 `8c4d73ee`，也通过[固定样例](evidence/pipeline/validation/rejoined-fixed.json.gz)和 [COCO128](evidence/pipeline/validation/rejoined-coco.json.gz) 的完整回归。[实测 Engine 构建参数](evidence/pipeline/variants/final.build.json) · [重建参数](evidence/pipeline/rebuilt-joins/optimized.build.json)

### 6.3 重做数值检查

已有 [dump_outputs 与验证程序](../../../../tools/engine_validation/) 的情况下，运行以下命令。把 `sel` 改为新构建的目录即可验证重建结果。验证器会检查两次执行是否确定，再对照原始 Engine。

```bash
py=.venv-export/bin/python
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for group in fixed coco; do
    images="$verify/fixtures"
    if [ "$group" = coco ]; then images="$coco"; fi
    "$py" tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
        --fixtures "$images" --control weights/yolo26m.fp16.engine \
        --candidate "$sel/optimized.engine" --plugin "$sel/libpipeline.so" \
        --output "artifacts/recheck-pipeline-$group"
done
```

中间值测试需要本机 TensorRT Python 绑定、上轮 ONNX、原窄卷积图及缓存。在仓库根目录执行，结果写入新目录。归档还记录了各执行文件、图和输入的哈希。

```bash
src=tools/engine_plugins
roof=artifacts/yolo26m-roofline
export PYTHONPATH="$src:artifacts/yolo26m-sub3/pylib"
tmp=$(mktemp -d)
first=artifacts/yolo26m-pipeline/first-selected
graph="$first/optimized.onnx"
lib="$first/libpipeline.so"
"$py" "$src/check_front.py" --exit160 "$base/optimized.onnx" "$graph" "$lib" "$tmp/front.json"
"$py" "$src/check_wide.py" "$base" "$graph" "$lib" "$tmp/wide.json"
"$py" "$src/check_attention.py" "$base/optimized.onnx" "$graph" "$lib" \
    "$base/optimized.cache" "$tmp/attention.json"
"$py" "$src/check_projection_graph.py" "$roof/narrow.onnx" "$graph" "$lib" \
    "$tmp/projections.json" --cache "$roof/narrow-base.cache" --force-tactic \
    --cases entry4 exit4 up40 neck exit16 head0 head1
"$py" "$src/check_projection_graph.py" "$roof/narrow.onnx" "$sel/optimized.onnx" \
    "$sel/libpipeline.so" "$tmp/joins.json" --cache "$roof/narrow-base.cache" \
    --force-tactic --cases exit6 exit13 exit19 join19
```

### 6.4 离线复核计时和轨迹

归档保留三轮配对的逐次计算时间、两次长测、两张图各版本的 CUPTI 轨迹、插件反汇编、层清单、数值验证和配置枚举结果。[复核程序](../../../../tools/engine_profile/pipeline.py)使用 Python 标准库，不需要 GPU。它检查同名版本和输入的哈希、推荐版精度报告中的 Engine 和插件身份、每轮样本、分位数、配对差值、每帧启动顺序与改动位置。最后生成逐核排名、分组表与静态指令统计。

```bash
data=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/pipeline
(cd "$data" && sha256sum -c --quiet SHA256SUMS)
dest=$(mktemp -d)
python3 tools/engine_profile/pipeline.py "$data" "$dest/summary"
for path in "$dest/summary"/*; do
    cmp "$path" "$data/$(basename "$path")"
done
```

