# YOLO26m 的卷积与跨分支融合实验

后续[多尺度分支、卷积与注意力优化](multiscale.md)在本页版本上继续改写，达到 2.51099 ms 的纯推理 P50。下文保留本轮数据及其预算。

2026-12-14 · GeForce RTX 3060 12 GB · TensorRT 8.6.1.6 · CUDA 11.8 · Nsight Compute 2022.3 · 静态 FP16 · Batch 1 · 640 × 640

**纯推理 P50 从 2.90210 降至 2.66748 ms，减少 234.62 µs（8.08%）。** P99 从 2.93274 降至 2.69727 ms。最终版在 8,000 次配对测速和独立 10,000 次长测中均低于 2.8 ms。149 个输入的 268,200 个原始输出值与最初的 FP16 Engine 逐位一致。实测文件另存，应用默认 Engine 保持不变。

最值得复用的方法是沿着拼接找到下一个卷积。最近邻上采样会产生四份完全相同的低分辨率特征。把它们的共同部分只算一次，让四个高分辨率位置分别继续累加，能同时减少显存搬运和矩阵运算。这个局部路径的跟踪时间从 154.58 降到 75.03 µs。[关键推导](#32-最近邻上采样能少做多少乘法) · [配套文件与重建命令](#7-使用与复现)

[上一轮 Nsight Compute 实测](nsight-compute.md) · [模型算量](model-cost.md) · [本机 Roofline](roofline.md) · [本轮数据](evidence/projections/) · [构建脚本](../../../../tools/engine_plugins/build_projections.sh)

## 1. 怎样比较才公平

- 性能对照 `old` 是上一轮选用的 `combined.engine`（SHA-256 前八位 `644fb257`），已经包含窄卷积、SPPF、QKV 等优化。上次 P50 是 2.90186 ms。本轮重新跑了两批基线，分别在各自批内对照，避免把温度、频率等变化算进优化效果。
- 精度对照始终是原始 `weights/yolo26m.fp16.engine`。输入 FP32 NCHW [1,3,640,640]，输出 FP32 [1,300,6]。不改预处理、后处理、阈值和输出排序，不做 INT8 量化，不重训。
- 测速用 [bench.py](bench.py) 调用 trtexec，单流、CUDA Graph、设备常驻输入、无 H2D/D2H。每版每张图四轮，在四个出场位置各出现一次。每轮单独启动进程，预热 1,200 ms 再计 1,000 次。bus 和 zidane 各 4,000 次。P50 为合并样本中位数，P95/P99 用升序下标 `round((n−1)×p)`。以下均为 GPU Compute Time，不包含图片解码、构建、反序列化、首次捕获 Graph 或结果回传。
- CUPTI 用于找出时间花在哪段代码。NCU 用于核对流量、指令、资源和等待。两者分开采集，正式测速不开分析器。频率随负载变化。TensorRT 提示链接 cuDNN 8.9.0、实际载入 8.2.1，各版本在同一环境比较。

### 第一批先单改卷积，再合并生产者和消费者

| 逐步增加的改动 | kernel 数 | P50 ms | P95 ms | P99 ms | ≥2.8 ms 次数 |
|---|---:|---:|---:|---:|---:|
| old，上一轮选用版 | 167 | 2.89795 | 2.92053 | 2.92664 | 8,000 |
| pair，换 K2、K13 | 167 | 2.86304 | 2.89075 | 2.89795 | 7,877 |
| front，改 model.2 两级分支、窄卷积访存和入口 | 164 | 2.77393 | 2.79761 | 2.80469 | 232 |
| neck，再改 K25 与 model.14–16 的上采样路径 | 163 | 2.71265 | 2.74121 | 2.75146 | 0 |

按轮次和图片配成 8 对，前三步分别节省 34.79、90.09、60.98 µs（每对 P50 之差的中位数）。每一步的 8 对都更快。neck 相对 old 的合并 P50 降幅 6.39%。独立预热 2 s 后，neck 连续跑 bus 10,000 次，P50 为 2.73413 ms，P99 为 2.75391 ms，最大 2.76562 ms。[逐轮结果](evidence/projections/paired/runs.csv) · [配对差值](evidence/projections/paired/stats.json) · [逐次时间](evidence/projections/paired/compute.csv.gz) · [长测](evidence/projections/long-stats.json)

### 第二批把新出现的复制继续追到下一个消费者

| 版本 | kernel 数 | P50 ms | P95 ms | P99 ms | 最大 ms | 单流图/s |
|---|---:|---:|---:|---:|---:|---:|
| old，上一轮选用版 | 167 | 2.90210 | 2.92358 | 2.93274 | 2.96130 | 344.82 |
| neck，复测第一批最优版 | 163 | 2.71777 | 2.73926 | 2.75049 | 2.78528 | 367.96 |
| exit，再融合 model.16 出口 | 162 | 2.69116 | 2.71069 | 2.71777 | 2.73303 | 371.81 |
| **tail，出口和内部两路都融合** | **159** | **2.66748** | **2.68896** | **2.69727** | **2.74646** | **375.09** |

- 8 对测试中 tail 全部快于 old，各对中位数缩短 218.02–241.70 µs，差值中位数 237.06 µs。相对 neck，单改出口中位节省 26.74 µs，叠加内部两路又省 23.44 µs，这两步也都是 8/8 更快。最大单次值在 exit 更低，按中位数和 P99 选择 tail。
- 吞吐按 8,000 除以该版本 8 次正式测量的 host wall time 之和。第二批记录到 49–74°C。GPU 利用率至少 90% 的样本里，old 和 tail 的 SM 频率中位数分别为 1,860 和 1,845 MHz。两版没有锁频。
- **长测**　tail 单独预热 2 s，再用 bus 连续执行 10,000 次，P50 为 2.68750 ms，P95 为 2.69922 ms，P99 为 2.70117 ms，最大 2.71094 ms。与配对实验合计 18,000 次都低于 2.8 ms。测速只覆盖两个常驻输入和本机当时的负载，不能据此承诺线上每帧都在 2.8 ms 以内。

[逐轮结果](evidence/projections/confirm/runs.csv) · [完整逐次时间](evidence/projections/confirm/compute.csv.gz) · [每对差值](evidence/projections/confirm/stats.json) · [吞吐分母](evidence/projections/confirm/host-seconds.json) · [设备遥测](evidence/projections/confirm/results.json.gz) · [连续长测](evidence/projections/endurance-stats.json) · [长测原始时间](evidence/projections/endurance.json.gz)

## 2. 先从一层卷积入手

下文 K 编号始终以 old 的 167 次 GPU 启动为准。计算图改写后要按照张量名称重新对应。同一个 ONNX 节点可能被折叠进另一个 kernel，一次插件调用也可能引入相邻的复制。

### 2.1 固定对照算法，比较 34 个 CUDA 配置

从上一轮窄卷积 ONNX 中截出 Conv → Sigmoid → Mul，给定连续 FP16 HWC8 输入和输出。固定 TensorRT 卷积 tactic，使用两组标准正态输入，随机种子 23，先逐位比对，然后用第二组输入预热 40 次，再以 CUDA Event 测 7 轮，每轮 250 次，取每轮平均耗时的中位数。计时只用于挑候选，整图另测。

| 层和空间尺寸 | 形状 | 配置数 | TensorRT µs | 最快候选 µs | 选择 |
|---|---|---:|---:|---:|---|
| [K2](evidence/projections/k2-inter.json) · 320²→160² | 3×3，步长 2，64→128 | 10 | 129.42 | 111.56 | 0，128×128×64，2 级 |
| [K13](evidence/projections/k13-exact.json) · 160² | 1×1，192→256 | 12 | 118.15 | 95.18 | 7，64×256×32，2 级 |
| [K25](evidence/projections/k25-force.json) · 80² | 1×1，384→512 | 12 | 86.25 | 78.71 | 7，64×256×32，2 级 |

K2 对照 ID 为 `0x10988d21fd0dee65`，K13、K25 为 `0x3ad5c48c521207bf`。K25 小图自动选择的算法曾与整图不同，表里使用强制选择并核对过的重测结果。34 个配置均通过了各自的两组逐位检查。用整理后的源码重新编译并复测一遍，最快配置编号不变，实测 [K2](evidence/projections/recheck/k2.json) 112.10 µs、[K13](evidence/projections/recheck/k13.json) 95.30 µs、[K25](evidence/projections/recheck/k25.json) 79.35 µs。

**K2 的改法。** [stride2.cu](../../../../tools/engine_plugins/projections/stride2.cu) 让一个线程块处理 16×8 个输出位置和 128 个通道。每次取一个卷积核位置的 64 个通道，按原顺序走完九个位置。用 cp.async 提前加载下一块并补零，ldmatrix 取寄存器片段，再用 FP16 累加的 16×8×16 MMA。由三级缓存改为双缓冲，把每块的动态共享内存从 96 降到 64 KiB。每个 warp 的输出块改成 32×64，线程块从 4 个 warp 改为 8 个。两项变化一起改善了可供调度的 warp 数。

**1×1 的改法。** [gemm.cuh](../../../../tools/engine_plugins/projections/gemm.cuh) 把空间位置展成矩阵行，输出通道为列。K13 和 K25 用 64 行、256 列，每次归约 32 个通道，每 warp 负责 32×64。离线以 32 个输出通道为一组重排权重和偏置，使每个线程最后一次能连续写 8 个 half。偏置和 SiLU 在写回前执行。分支版用同一套 MMA，只在归约越过通道边界时切换输入指针。

**一次未通过的数值试验。** 用 NumPy 默认方式将权重转为 half，K13 首个随机样本有 19,528 个值逐位不符。[首轮记录](evidence/projections/k13-r1.json.gz) 保留了失败结果。对恰好位于两个可表示值中间的权重和偏置，本机这套构建用远离零方向打破平局后通过了比较。这个结论只针对已测试的权重和 TensorRT 环境。不能用放宽阈值或改输出顺序消去误差。

### 2.2 为什么 K25 单层省 7.54 µs，直接换进 Engine 反而吃亏

第一次只给 pair 加 K25，调用数从 167 变成 168。TensorRT 之前能让该卷积直接写入后面拼接张量的一段。换成插件以后，Inspector 在拼接前多了 `/model.4/cv2/act/Mul_output_0 copy`。这块特征有 512×80×80 个 half，单向 6.5536 MB，读写共 13.1072 MB。新增那次复制在该次轨迹里耗时 40.99 µs，远大于孤立卷积的收益。因此未选择这个组合。[失败图的调用表](evidence/projections/engines/pall.trace.csv) · [对应 Inspector](evidence/projections/engines/pall.layers.json.gz)

后来让下一层直接消费原来的两路输入，K25 才能保留自己的连续输出。neck 版还在下一次拼接出现了一个新 copy，位置移到 `/model.16/cv1/act/Mul_output_0 copy`，张量为 256×80×80。该版 K91 读写合计 6.5536 MB，初测约 22 µs。第二批 exit 和 tail 两版都取消了这次复制。**判断插件是否有效，至少要检查所有消费者的输入布局、分支复用和整图的内核序列。**

## 3. 这次在图上具体做了什么

原始模型结构、训练参数和对外接口保持不变。用 [fuse_projections.py](../../../../tools/engine_plugins/fuse_projections.py) 改写已优化的窄卷积图。在这张 ONNX 中，节点数从 453 降到 420，普通 Conv 从 101 降到 89，Concat 从 24 降到 19，Resize 从 2 降到 1。新增 8 个单输出 YoloProjection 和 2 个双输出 YoloDual。[TensorRT 接口和固定形状](../../../../tools/engine_plugins/projections/plugins.cu)

| old 的 K | tail 的 K | 对应算子及改动 |
|---|---|---|
| 2、3 | 2、3 | model.1 下采样卷积和 model.2 入口 1×1，各一次融合 SiLU 写回 |
| 4、5、10 | 4 | model.2 的两路投影和两路激活合在一起，输出各 32 通道 |
| 6–9 | 5–8 | 四个 32 通道窄卷积，改装载和共享内存布局 |
| 11–12 | 9 | 直接从两路 32 通道特征读，去掉残差输出的拷贝 |
| 13 | 10 | model.2 出口从 128 和 64 两个输入直接归约到 256 通道 |
| 25 | 22 | model.4 出口投影，384→512，可直接交给后面的跨尺度融合 |
| 84–86 | 81 | model.14 最近邻上采样、model.15 拼接所需复制、model.16 入口卷积及激活 |
| 87、88、93 | 82 | model.16 的双路投影，输出各 64 通道 |
| 89–92 | 83–86 | 四个 64 通道卷积，沿用 TensorRT |
| 94–95 | 87 | 64 + 64→128，去掉内层复制 |
| 96 | 88 | 256 + 128→256，消除 neck 版新增的外层复制 |

### 3.1 两路分支与窄卷积

前几轮为了去除 Split，把部分卷积输入拓宽，在前一半通道填了零权重。这里读取原始系数并强制检查前一半全零，确认两臂来自同一输入，再把后一半权重合成一张矩阵。model.2 每位置从 128×64 降到 64×64，model.16 每位置从 256×128 降到 128×128。两处各少算 0.2097152 GFLOP。输出分别写到两个真实缓冲区，后续分支可以独立取用。TensorRT 在旧版已经能合并两臂的卷积，仍需两次逐点激活。新版同时省下了这两次调用。

[四个窄卷积](../../../../tools/engine_plugins/projections/narrow_tuned.cuh)仍使用 16×8 输出块。含边缘的输入块是 18×10，每个像素四个 16 字节段。先按连续列读取中间的 16 列，再用 80 个线程处理两边的列。这样主循环不需要每次都按 18 取商余。残差与输出暂存复用同一块共享内存，用异或重排地址，减少相邻线程访问同一存储体时的冲突。保持上一轮区分普通与残差版本的舍入位置。

### 3.2 最近邻上采样能少做多少乘法

`model.13` 产生 512×40×40，最近邻放大两倍后，与来自 `model.4` 的 512×80×80 沿通道拼接，最后做 1024→256 的 1×1 投影。原程序中，2×2 的四个输出位置在前 512 个通道读到完全相同的值。后 512 个通道来自高分辨率跳连，四个位置的值可能完全不同。

1. 把一个低分辨率像素及其四个子像素分给同一 warp。先按原归约次序计算前 512 通道的部分和，每个低分辨率位置只算一次。
2. 在通道 512 的边界直接复制寄存器中的 FP16 累加器，得到四份完全相同的中间状态。这里既不加偏置也不做激活。
3. 每份从对应的高分辨率位置继续做剩余的 512 通道 MMA，结束后只加一次偏置、做一次 SiLU，恢复正确的空间顺序写出。这样保留了原始累加顺序，避免先分别求两路完整的和、再相加时改变舍入。
4. 图改写只接受固定的 2× 最近邻、asymmetric 坐标映射、floor 取整、指定拼接次序和已知形状。检查到额外消费者、非零填充权重或不匹配的参数就停止改写。

原投影需要 `2 × 6400 × 1024 × 256 = 3.3554432 GFLOP`。现在是 `2 × (1600 + 6400) × 512 × 256 = 2.097152 GFLOP`。两者相差 **1.2582912 GFLOP（37.5%）**，另省去独立上采样和物化拼接。这只有在低分辨率输入排在归约最前面时才适合直接复用。

## 4. 硬件计数器能解释哪些改进

两张图各采 64 帧 CUPTI，每帧检查同一上下文、同一流、每次调用的顺序和启动参数。NCU 使用前一轮同哈希的 old 采集，tail 本轮重新采集，每张图取预热 24 次后的一次 enqueue，kernel replay 每个核 12 遍，无锁频，cache-control none。每个 Engine 的两张图分别有 167 或 159 条完整记录。用 [projection_counters.py](../../../../tools/engine_profile/projection_counters.py) 将计数器与轨迹按顺序、符号、grid、block、寄存器和共享内存对应，再核对输入、Engine、插件哈希。下表时间是 bus 每核 64 帧中位数之和，MB 为计数器读写之和除以 10⁶。两种数据来源有不同的重放和缓存条件，不能直接用两列相除冒充实测带宽。

[old bus](evidence/projections/old-bus.csv) · [tail bus](evidence/projections/tail-bus.csv) · [old zidane](evidence/projections/old-zidane.csv) · [tail zidane](evidence/projections/tail-zidane.csv) · [旧版原始 NCU](evidence/ncu/experiment/ncu-combo-bus/) · [新版原始 NCU](evidence/projections/ncu-bus/)

| 对应区域 | old µs | tail µs | old DRAM MB | tail DRAM MB | Tensor 指令数变化 |
|---|---:|---:|---:|---:|---:|
| K2 | 134.70 | 110.82 | 21.94 | 22.45 | 921,600 不变 |
| K3 | 61.64 | 41.44 | 13.16 | 13.20 | 204,800 不变 |
| model.2 双路和激活 | 60.95 | 20.39 | 17.64 | 6.40 | 102,400 → 51,200 |
| K6–9 窄卷积 | 73.19 | 64.25 | 16.15 | 15.37 | 460,800 不变 |
| K11–12 | 39.33 | 18.29 | 10.39 | 6.44 | 51,200 不变 |
| K13 | 117.51 | 95.78 | 23.58 | 22.48 | 614,400 不变 |
| K25 | 85.72 | 76.18 | 12.93 | 16.56 | 614,400 不变 |
| K84–86 跨尺度路径 | 154.58 | 75.03 | 38.67 | 19.57 | 819,200 → 512,000 |
| model.16 双路和激活 | 29.52 | 11.04 | 8.98 | 3.35 | 102,400 → 51,200 |
| K94–95 | 20.29 | 11.15 | 4.82 | 3.37 | 51,200 不变 |
| K96 | 44.32 | 38.13 | 8.54 | 8.65 | 307,200 不变 |

**两张图都支持相同结论。** bus 整图 DRAM 合计从 474.33 降到 437.96 MB，zidane 从 474.77 降到 438.15 MB。两张图的 Tensor 指令合计各从 17,753,056 降至 17,343,456，恰好少 409,600 条。差额由两处双路投影各 51,200 条和跨尺度路径 307,200 条组成。zidane 的跨尺度路径从 158.86 降到 77.09 µs。NCU 记录之间受缓存和回写时机影响，每层 DRAM 字节数未必等于张量逻辑字节数。CUPTI 各核中位数也不能相加代替整图 P50。

### 4.1 哪些卷积在等，哪些已经接近上限

| old → tail，bus | 每线程寄存器 | 实际占用率 % | Tensor 活跃 % | DRAM 吞吐 % | 长记分板 % | 数学管线繁忙 % |
|---|---|---|---|---|---|---|
| K2 → 2 | 212→128 | 8.32→16.50 | 52.81→63.50 | 44.03→53.82 | 14.68→8.33 | 29.37→44.15 |
| K3 → 3 | 103→62 | 16.08→31.04 | 24.82→40.20 | 55.24→88.85 | 26.61→34.08 | 7.89→16.19 |
| K13 → 10 | 210→108 | 16.62→31.65 | 40.68→52.24 | 54.60→66.22 | 12.70→36.49 | 33.46→21.18 |
| K25 → 22 | 210→108 | 16.64→31.50 | 56.07→61.89 | 41.09→57.73 | 7.53→31.07 | 46.78→28.77 |

- **K2 的并发限制得到缓解。** 占用率接近翻倍，每调度器平均可发射 warp 从 0.15 升至 0.30，issue active 从 15.35% 升至 23.39%。固定延迟依赖的 wait 从 30.43% 降到 17.84%。此时更常遇到数学管线已忙。显存传输量几乎没降，主要收益更符合改善并发、隐藏延迟的解释。
- **K3 转向搬运受限。** 新版两张图的 DRAM 吞吐分别为 88.85% 和 88.83%。单独继续改矩阵分块未必有大收益。相邻的新版 K4、K9 在 bus 上也达到 86.27%、89.30%。下一步优先尝试减少物化的特征，注意 K3 输出还被外层旁路使用。
- **K13、K25 变快时，部分等待占比反而变大。** 动态共享内存都从 72 降到 40 KiB，线程块可驻留数量上升，Tensor 活跃度也升高。但 K25 的 L2 请求从 112.8 万扇区增至 174.4 万，读写显存多了 3.63 MB。较小的块会改变跨块复用，值得比较相同块形状下的预取距离和调度次序。长记分板反映等待 L1TEX 路径相关的依赖，不能据此认定有 31.07% 的整图时间在等 DRAM。各 warp 可以互相覆盖等待。
- **窄卷积的访存布局有改善。** 四层共享内存读冲突计数合计 60,138→17,968，写冲突 28,083→1,035。它们的 L2 扇区数略增，所以收益不能简单归因于缓存命中率。这里同时更改了取数和寄存器约束，未单独量出每项贡献。
- **上采样路径的关键是消除重复工作。** 原 K84 和 K85 的 DRAM 吞吐达到 89.16%、89.51%，原 K86 Tensor 活跃 71.49%。新 K81 的 Tensor 活跃 55.47%，DRAM 吞吐 73.42%，这两个比率都低于各自旧核的峰值，但总耗时减半。相同的输入输出做了更少的搬运和乘加。

## 5. Roofline 与下一轮优先级

原始 ONNX 为 20,411,132 个推理参数、68.425728 GFLOP。沿用[上一轮工作量口径](roofline.md)，旧版扩宽投影后为 69.736448 GFLOP。减掉两处零通道和跨尺度的重复归约，新版约为 `69.736448 − 2×0.2097152 − 1.2582912 = 68.0587264 GFLOP`。按已确认的 m16n8k16 形状，减少的 409,600 条 Tensor 指令乘以 4,096 FLOP 也正好等于 1.6777216 GFLOP。这个换算只用在这些已核实形状的差额，实际全图还有通道补齐、其他指令、池化和排序。

把新版矩阵工作量除以标称稠密 FP16 峰值 50.95 TFLOP/s，得到 1.336 ms。用本机微基准 45.324 TFLOP/s，得到 1.502 ms。用 bus 整图约 438 MB 除以本机连续读写 332.565 GB/s，得到 1.317 ms。取后两个数的较大值，仅能得到所有计算与访存都能充分重叠时的粗略参照。层间依赖、非矩阵操作、小块利用率和缓存行为都使这比真实推理更乐观。不能把实际用时减去 1.502 ms 当成可以直接拿回的时间。

按相同的原始模型 68.425728 GFLOP 除以 P50，等效吞吐由 23.58 提升到 **25.65 TFLOP/s**。这是跨版本的任务吞吐，不能当成硬件 Tensor Core 利用率。

若继续向 2.6 ms 探索，按本批 P50 还差 67.48 µs。新版最慢的两层 K11、K23 分别约 175.85、165.05 µs，对应旧 K14 和 K26，Tensor 活跃 78.72%、86.92%，长记分板只有 2.73%、0.82%。如果只优化它们，需要合计缩短约 20%，现有指标没有显示这么大的纯等待。更值得先测的两项是新版 K3、K4、K9 的中间特征读写，以及 K10、K22 减少每块工作量后增加的访存请求。这个 2.6 ms 仅作下一步的预算示例，本轮没有达到。

## 6. 输出验证与适用范围

1. [独立微图](evidence/projections/graph.json) 覆盖所有 10 个新插件位置。用真实权重和 FP16 HWC8 输入，每个位置四组标准正态数据，种子 23，按名称对齐两臂输出。每处对照卷积的 tactic 名称和 ID 都与 old 整图匹配。98,304,000 个 FP16 值逐位相同，没有非有限值。这样还可以发现被后续检测筛选掩盖的中间误差。
2. [固定 21 张](evidence/projections/validation/ptail.json.gz)与 [COCO128](evidence/projections/validation/ptail-coco.json.gz) 对照原始 FP16 Engine，每个输入每个 Engine 执行两次，检查确定性。共 268,200 个原始 FP32 元素，按顺序逐位差异为零。0.25 阈值下的 91 + 775 = 866 个检测，类别、分数、框和顺序均一致。
3. 这套验证支持本机静态形状候选的回归结论。没有测完整 COCO 验证集 mAP，也不保证未测试输入、不同 TensorRT tactic、其他精度、动态尺寸或其他 GPU 逐位相同。权重中点处理、SiLU 和半精度归约都应在换环境后重验。

## 7. 使用与复现

### 7.1 加载实测配套文件

本地 `artifacts/yolo26m-projections/selected/` 保存第二批 tail 的实测二进制，[文件哈希](evidence/projections/selected.sha256) 前八位为 Engine `18cff540` 和插件 `838ff5df`。先加载同目录的动态库再反序列化 Engine。同一进程不要同时加载老版库，几个插件共用注册名。原应用、默认模型路径和前几轮文件均保留。以下命令在仓库根目录执行。

```bash
set -e
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
(cd "$sel" && sha256sum -c SHA256SUMS)
/usr/local/TensorRT/bin/trtexec --loadEngine="$sel/optimized.engine" \
  --staticPlugins="$sel/libprojections.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=1200 --iterations=1000 --duration=0
```

### 7.2 按原构建配置生成新候选

[构建脚本](../../../../tools/engine_plugins/build_projections.sh) 以老版的窄卷积图和 timing cache 为输入。如果本地没有这些文件，先按[上一轮构建](nsight-compute.md#72-从已选第三轮图重新构建)生成 `narrow.onnx` 与 `combined.cache`，替换下方前两个路径。工作空间 1,024 MiB，builderOptimizationLevel 3，FP16，静态 sm_86。构建工具复制缓存到新目录，保留原件。需要 nvcc、TensorRT 8.6、ONNX、NumPy 和前几轮准备的图像与校验工具。

```bash
set -e
base=artifacts/yolo26m-roofline
run=artifacts/reproduce-projections
sh tools/engine_plugins/build_projections.sh "$base/narrow.onnx" "$base/narrow-base.cache" "$run"
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for tag in fixed coco; do
  images="$verify/fixtures"
  if [ "$tag" = coco ]; then images="$coco"; fi
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$run/optimized.engine" \
    --plugin "$run/libprojections.so" --output "$run/val-$tag"
done
PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python \
  tools/engine_plugins/check_projection_graph.py "$base/narrow.onnx" "$run/projections.onnx" \
  "$run/libprojections.so" "$run/graph.json" --force-tactic \
  --cases neck front dual inner split13 k2 k25 dual16 inner16 exit16
```

本轮从上述脚本实际重建的 [Engine](evidence/projections/rebuild/optimized.build.json) 为 `077c08ed`、库为 `a163d575`，二进制哈希与测速文件不同。两版 ONNX 和导出的 [Inspector](evidence/projections/rebuild/optimized.layers.json.gz) 与[实测版](evidence/projections/engines/ptail.layers.json.gz)逐字节一致。重建版通过了[固定集](evidence/projections/validation/rebuild.json.gz)和 [COCO128](evidence/projections/validation/rebuild-coco.json.gz) 两轮校验。文中的速度使用第 7.1 节那对文件。

若要复现各步，给 `fuse_projections.py` 传入以下参数，按 [build_variant.py](build_variant.py) 使用同一初始 cache 的副本。旧窄卷积使用 `narrow.cu` 默认编译，新布局通过 `-DYOLO_NARROW_TUNED` 选择。表内均为完整参数，exit 和 tail 分别从 neck 出发。中间版实际使用过不同阶段的编译库，文件哈希和逐轮命令见两批 inputs.json 和 results.json.gz。

| 名称 | 图改写参数 | 窄卷积布局 |
|---|---|---|
| pair | `--layers 2 13` | 旧 |
| front | `--layers 2 13 --split13 --inner --front` | 新 |
| neck | `--layers 2 13 25 --split13 --inner --front --neck` | 新 |
| exit | `--layers 2 13 25 --split13 --inner --front --neck --exit16` | 新 |
| tail | `--layers 2 13 25 --split13 --inner --front --neck --tail` | 新 |

### 7.3 单层配置搜索与整图配对

同一份 [CUDA 模板](../../../../tools/engine_plugins/projections/) 保留了单层搜索入口。复测时使用与第 2 节相同的算法编号和输入种子。这里取重新编译后的实现，耗时随机器状态变化。小图脚本默认读取本机上一轮 Inspector 和第三轮 cache，路径不同时可传 `--inspector`、`--cache`、`--model`。

```bash
set -e
src=tools/engine_plugins
work=$(mktemp -d)
nvcc -std=c++17 -O3 -arch=sm_86 --cudart=shared -shared -Xcompiler=-fPIC \
  -DYOLO_PROJECTION_SWEEP "$src/projections/stride2.cu" "$src/projections/sweep.cu" -o "$work/sweep.so"
for k in 2 13 25; do
  options=()
  limit=11
  if [ "$k" = 2 ]; then limit=9; fi
  if [ "$k" = 25 ]; then options+=(--force-tactic); fi
  PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python "$src/check_projections.py" \
    "$k" "$work/sweep.so" "$work/k$k.json" --modes $(seq 0 "$limit") --interleave \
    --rounding away --iterations 250 --rounds 7 "${options[@]}"
done
```

仅比较上一轮和新版时可用下面的两版交替测试。正式数据还加了两组中间版，四版次序和输入文件哈希可在[第二批记录](evidence/projections/confirm/results.json.gz)和[清单](evidence/projections/confirm/inputs.json)中核对。

```bash
set -e
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
old=artifacts/yolo26m-roofline/selected
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
python3 "$exp/bench.py" --engine old "$old/combined.engine" --engine tail "$sel/optimized.engine" \
  --plugin old "$old/libcombined.so" --plugin tail "$sel/libprojections.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" --iterations 1000 --warmup-ms 1200 \
  --output artifacts/reproduce-projection-bench
```

### 7.4 用现有数据离线复核，或在 GPU 上重新采集

归档含两批 64,000 条正式逐次 GPU 时间、两次各 10,000 条长测、逐图输出哈希、构建记录、Inspector、CUPTI TSV 和 NCU CSV。旧版 NCU 沿用上轮归档。下列命令不需要显卡，可重新生成四份逐核表，并逐字节比较。

```bash
set -e
e=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence
p="$e/projections"
(cd "$p" && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d)
for img in bus zidane; do
  for variant in old tail; do
    ncu="$p/ncu-$img"
    if [ "$variant" = old ]; then ncu="$e/ncu/experiment/ncu-combo-$img"; fi
    python3 tools/engine_profile/projection_counters.py "$p/$variant-$img.tsv" "$ncu" \
      "$p/confirm/inputs.json" "$variant" "$img" "$tmp/$variant-$img.csv"
    cmp "$tmp/$variant-$img.csv" "$p/$variant-$img.csv"
  done
done
```

本机原生报告保存在 `artifacts/yolo26m-projections/ncu-{bus,zidane}/capture.ncu-rep`。重新测量时使用新目录。下面假设当前用户有权限读取 GPU 计数器。驱动限制时需获授权后为 capture_ncu.py 增加 `--auth sudo`，本轮未改动驱动权限。若图有变化，要重新核对启动数和对应关系。

```bash
set -e
sel=artifacts/yolo26m-projections/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
run=$(mktemp -d)
sh tools/engine_profile/build.sh "$run/kernel_trace"
for img in bus zidane; do
  YOLO_TRACE_REQUESTS=64 "$run/kernel_trace" "$sel/optimized.engine" "$inputs/$img.bin" \
    "$run/tail-$img.tsv" graph "$sel/libprojections.so"
  python3 tools/engine_profile/capture_ncu.py "$run/kernel_trace" "$sel/optimized.engine" \
    "$inputs/$img.bin" "$sel/libprojections.so" "$run/ncu-$img" --expected 159
done
```
