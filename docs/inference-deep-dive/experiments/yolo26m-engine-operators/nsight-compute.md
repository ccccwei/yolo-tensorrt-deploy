# YOLO26m 的 Nsight Compute 实测与窄卷积优化

后续[卷积与跨分支融合](projections.md)对本页的 K2、K13、K25、上采样复制和两个分支块做了改写，实测 P50 为 2.66748 ms。下文保留当时的结果和下一步估算。

2026-12-14 · RTX 3060 12 GB（GA106，28 SM）· TensorRT 8.6.1.6 · CUDA 11.8 · Nsight Compute 2022.3 · FP16 · 1×3×640×640

**摘要**　四个窄卷积的跟踪均值合计从 128.82 降至 74.10 µs，L2 扇区数减少 72.4%。再加上 SPPF 128 位访问，整图单流 P50 从 2.96753 降到 **2.90186 ms**，8 对测试均更快。149 张图片的全部原始 FP32 输出逐位一致。距 2.8 ms 还需 101.86 µs。[整图数据](#6-整图究竟省了多少) · [加载与复现](#7-使用和复现)

[上一轮逻辑 Roofline](roofline.md) · [热点硬件指标](evidence/ncu/baseline/hotspots.csv) · [分组统计](evidence/ncu/baseline/summary.json) · [采集程序](../../../../tools/engine_profile/capture_ncu.py) · [校验与汇总](../../../../tools/engine_profile/ncu_summary.py)

## 1. 从上轮推测走到硬件采样

上轮观察到 K2、K6–K9、K13、K25 这七个卷积占 CUPTI 跟踪时间的 15.64%。按张量边界估算，出现了三个值得检验的猜想。K2 可能并发不足。K6–K9 的窄通道可能导致取数和矩阵分块低效。K13、K25 都是约 2.517 GFLOP 的 1×1 卷积，是否有一个已跑满显存带宽？

### 1.1 采样边界

1. 对照使用 `fast.engine`（`cf4b88af`）与 `libyolo.so`（`35f953a2`）。比对输入、引擎、插件和运行器 SHA-256。驱动 525.147.05 保持 `RmProfilingAdminOnly=1`。初次无权限采集日志仍保留在[上轮记录](evidence/roofline/ncu-capture.log)。本次经授权，仅在调用 NCU 时使用终端认证，未改驱动或锁频。TensorRT 仍提示链接 cuDNN 8.9.0，实际加载 8.2.1。各次对照都在同一环境。
2. 在同一 GPU 流中预先放好输入，先初始化 1 次、预热 24 次，再用 `cudaProfilerStart/Stop` 圈定一次 enqueue 和同步。`--profile-from-start off` 排除准备阶段。NCU 的 kernel replay 需要多轮重放，每轮只测一部分指标。本次完整指标集按日志每个 kernel 采 12 遍。NCU 期间禁用 runner 自身的 CUPTI 记录。
3. 先用 bus 试采，再增加 L2 吞吐、全局加载扇区与共享内存冲突等指标。最终基线只用下面三组完整采样。对每一组核查 167 个连续 ID、原始符号顺序、字节与时间单位、154 层映射、指标有效性。合计 501 条结果。采集日志与原始表按组保存。
4. 关闭 NCU 后单独跑 CUDA Graph 的 CUPTI 跟踪和正式 trtexec 配对。NCU 用来解释同一个 kernel 执行时的行为。实际整图耗时只认关闭 profiler 的 GPU Compute Time，单流、无 H2D/D2H，包含图内检测头与 TopK，不含图外前后处理。

| 输入与缓存控制 | DRAM 读 MB | DRAM 写 MB | 合计 MB | 写计数为零的层 | 原始数据 |
|---|---:|---:|---:|---:|---|
| bus，none | 282.929 | 191.661 | 474.590 | 0 | [计数器](evidence/ncu/baseline/ncu-bus/counters.csv.gz) · [分层](evidence/ncu/baseline/ncu-bus/measured.csv.gz) |
| zidane，none | 282.849 | 191.260 | 474.108 | 0 | [计数器](evidence/ncu/baseline/ncu-zidane/counters.csv.gz) · [分层](evidence/ncu/baseline/ncu-zidane/measured.csv.gz) |
| bus，all | 285.452 | 87.358 | 372.810 | 79 | [计数器](evidence/ncu/baseline/ncu-cold/counters.csv.gz) · [分层](evidence/ncu/baseline/ncu-cold/measured.csv.gz) |

1 MB 取 10⁶ 字节。`none` 表示不主动清缓存，多轮重放仍可能使数据变热。`all` 在重放前清缓存。这一组总读量略增，总写量明显减少，79 层没有在采样窗口内观测到显存写回。写入 L2 的脏数据可能在下一次调用或采样窗口之外才写回。因此表中合计只代表分开采集的实际硬件计数之和。不能据此宣称一帧 CUDA Graph 必然访问 474.59 MB，更不能把清缓存对应的差额当成优化收益。详见 [NVIDIA 对重放、缓存与测量误差的解释](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay)。

### 1.2 如何读硬件 Roofline

![实测 DRAM 算术强度、等效算力与五个 kernel 的跟踪对照](evidence/ncu/hardware.png)

图的横轴是每层算法 FLOP 除以 `dram__bytes_read.sum + dram__bytes_write.sum`，纵轴是同一层的算法 FLOP 除以 NCU 记录的 `gpu__time_duration.sum`。每次乘加按 2 FLOP 计算。对 K6，以 bus 基线为例，471,859,200 ÷ 3,226,112 ≈ 146.26 FLOP/B，471,859,200 ÷ 35,776 ns ≈ 13.19 TFLOP/s。K6 和 K8、K7 和 K9 数值接近，图上点有重叠。只绘制重点卷积，池化 K52 不计 MAC，在右图展示。右图用另一次独立 CUPTI 跟踪的算术平均时间，图中两边时间不混算。

两条参考线来自[本机微基准](roofline.md#32-设备峰值与本机校准)，大矩阵 FP16 累加 45.324 TFLOP/s，连续复制 332.565 GB/s，交点为 136.29 FLOP/B。推理中各阶段实际时钟、访存粒度、填充和激活不同。K6 的强度落在转折点右边，但实际取数延迟仍能限制发射效率。单一 DRAM Roofline 无法独立解释 L1、L2、shared memory 与并发。

## 2. 七个卷积逐一判因

下表使用相同的 bus 采样。除 GPU 时间、算术强度与每个调度器的可发射 warp 数外，其余值以 % 表示。用另一张图检验方向，详见[两输入与冷缓存的逐项明细](evidence/ncu/baseline/hotspots.csv)。

| 调用 | NCU µs | FLOP/B | Tensor 活跃 | DRAM 吞吐 | L2 命中 | 实际占用 | 可发射 warp | 发射活跃 | 长记分板 | 数学管线忙 | 固定延迟依赖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | 143.10 | 169.0 | 53.87 | 45.65 | 76.00 | 8.32 | 0.16 | 15.73 | 13.02 | 29.91 | 30.97 |
| K6 | 35.78 | 146.3 | 27.38 | 26.47 | 95.85 | 15.81 | 0.27 | 23.51 | 40.04 | 9.38 | 12.15 |
| K7 | 36.03 | 91.6 | 26.62 | 40.98 | 88.58 | 15.90 | 0.33 | 28.05 | 41.15 | 8.84 | 11.08 |
| K8 | 36.58 | 145.8 | 26.10 | 25.30 | 95.85 | 15.86 | 0.26 | 22.58 | 45.08 | 8.45 | 11.59 |
| K9 | 34.91 | 92.7 | 27.63 | 42.00 | 88.53 | 15.80 | 0.34 | 29.06 | 41.56 | 9.20 | 11.16 |
| K13 | 124.03 | 106.7 | 40.70 | 54.58 | 87.66 | 16.62 | 0.29 | 22.18 | 12.78 | 33.47 | 17.84 |
| K25 | 91.55 | 195.6 | 55.82 | 40.55 | 91.02 | 16.64 | 0.27 | 20.01 | 7.82 | 46.83 | 18.14 |
| K14 对照 | 191.97 | 350.4 | 78.92 | 32.31 | 89.97 | 16.66 | 0.21 | 15.27 | 2.75 | 63.94 | 17.62 |
| K26 对照 | 181.28 | 584.5 | 86.77 | 20.43 | 93.84 | 16.66 | 0.21 | 14.82 | 0.73 | 67.67 | 17.84 |

### 2.1 计数器的分母

- Tensor 活跃度取 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`，DRAM 吞吐取 `dram__throughput.avg.pct_of_peak_sustained_elapsed`。它们以持续峰值为参照，两者可以同时很高。读写字节数除以 GPU 时间得到的是 GB/s。
- 取 `sm__warps_active` 相对活跃周期峰值计算实际 occupancy。`smsp__warps_eligible.avg.per_cycle_active` 表示每调度器每活跃周期平均有几个 warp 已就绪。`smsp__issue_active` 衡量活跃周期内的指令发射活跃度。Tensor 指令通常跨多个周期执行，发射活跃度低时 Tensor 管线仍可能很忙。
- 长记分板 `long_scoreboard` 指等待依赖于 L1TEX 路径的结果，可能命中缓存。`math_pipe_throttle` 指需要的数学执行管线忙，`wait` 指固定延迟执行依赖。三项取 `smsp__warp_issue_stalled_*_per_warp_active.pct`。同一时刻其他 warp 仍可工作，各百分比都不能直接乘 kernel 耗时作为可消除的时间。参见 [NVIDIA Warp Stall Reasons](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons)。

### 2.2 K2 的问题在于缺少可用于重叠的工作

`model.1` 将 64×320×320 下采样至 128×160×160。当前 128×128×64 分块有 3 级流水，每块 128 线程，212 个寄存器/线程，动态共享内存 96 KiB。按 48 warp/SM 和一次最多 1 块计算，理论 occupancy 为 4 / 48 = 8.33%，两张图的硬件读数均为 8.32%。可发射 warp 只有 0.15–0.16。固定延迟依赖与数学管线忙各约 30%，显存吞吐低于 46%。证据支持并发余量很少，依赖链不容易隐藏。不能单靠更高 occupancy 预测提速。

### 2.3 K6–K9 最适合改取数方式

四层都在 160×160 上做 32→32 的 3×3 卷积，后接 SiLU，K7、K9 额外加残差。原 tactic 为 128×32×32、4 级流水。两个输入上，长记分板占 38.03%–45.08%，L2 命中 88.53%–95.85%，DRAM 吞吐只占 25.30%–42.08%。K6 的 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` 为 573,768 个 32 字节扇区，相当于约 18.36 MB 的全局加载请求，硬件实际 DRAM 读取约 1.66 MB。这两个数字位于不同层级，重复加载可在缓存中满足。每次请求仍需排队、返回并解除依赖。改善邻域复用、减少反复到达 L2 的请求有明确验证价值。

### 2.4 K13、K25 是同算量、不同数据量的对照

两层都用 128×256×32、3 级流水。K13 为 192→256、160×160，K25 为 384→512、80×80。实测 DRAM 访问量分别约 23.58 和 12.87 MB。K13 既有较高的数据搬运，也有 33.47% 的数学管线忙。K25 的数学管线忙升到 46.83%，长记分板只有 7.82%，Tensor 活跃度升到 55.82%。两者均没有接近 DRAM 峰值。K13 值得尝试跨分支直接写入和减少中间张量，K25 更适合比较矩阵分块与累加依赖。当前证据无法把具体周期精确分摊给某一条指令。

作为对照，K14 与 K26 虽然最慢，Tensor 活跃却接近 79% 和 87%，长记分板仅 2.75% 和 0.73%。K26 的 1,916,928 条 Tensor 指令比对应无补齐工作量的 1,843,200 条多 4%，与 1,600 个输出空间位置按 128 对齐到 1,664 一致。这个换算限于已确认的 `16×8×16` MMA 形状。一处更典型的带宽受限点在 K85，`model.14` 的复制达到约 312.54 GB/s，DRAM 吞吐 88.37%。优先设法消去复制，单纯更改拷贝指令的空间有限。

## 3. 先试 TensorRT 自带实现

使用 [selector_trial.py](../../../../tools/engine_profile/selector_trial.py) 调用 TensorRT 8.6.1 的 `IAlgorithmSelector`。读取基线 Inspector 的层名与 64 位 tactic ID，尽量锁定其余层。目标层候选要求 implementation、输入输出类型、格式、步幅和向量化信息与原选项兼容。独立构建禁用 timing cache，尝试将 K2 改为可选项中计时最低的另一种 tactic。原有 Engine、cache 和插件未覆盖。

| 调用 | 原 ID 的最好计时 µs | 其他兼容 ID 的最好计时 µs |
|---|---:|---:|
| K2 | 128.219 | 130.103 |
| K6 | 31.619 | 32.771 |
| K7 | 35.631 | 36.265 |
| K8 | 31.724 | 32.807 |
| K9 | 33.055 | 33.821 |
| K13 | 116.169 | 116.809 |
| K25 | 84.041 | 84.041 |

这里是一次 Builder 内部候选筛选。某些 ID 有多个输出步幅或实现，上表对匹配项取最小值。其他模型构建与正确性检查有一部分与该进程重叠，因此这组数字只用于选择验证方向。K2 初筛的 41 个兼容备选中，原本的 `0x10988d21fd0dee65` 仍靠前。将它换为 `0xceace74c60263a32` 后，分块仍为 128×128×64，但从 3×3 特化变成通用实现。最终 Inspector 由 175 条变成 181 条，Reformat 实际由 20 变为 19，额外条目含 NoOp。出现了目标之外的布局变化。审计拒绝导出候选 Engine，未将筛选时间计为实测收益。[候选清单](evidence/ncu/k2-trial/choices.jsonl.gz) · [审计](evidence/ncu/k2-trial/audit.json) · [候选 Inspector](evidence/ncu/k2-trial/trial.layers.json.gz)

## 4. 针对取数路径写窄卷积 Plugin

### 4.1 如何做

[图改写程序](../../../../tools/engine_plugins/fuse_narrow.py)检查算子、尺寸、连接、额外消费者和权重。原有四段 3×3 Conv、Sigmoid、Mul 及两处残差 Add 共 14 个 ONNX 节点，替换为四个 `YoloNarrow`。TensorRT 原先已经把这四段各自融合为一个 kernel。本轮仍然是四次 launch，分支顺序和残差依赖不变。前后 Engine 每帧都是 167 次调用。

[CUDA 实现](../../../../tools/engine_plugins/narrow.cu)限定 Batch 1、FP16 HWC8、通道 32、空间 160×160、步长 1。每层权重 32×32×3×3 与偏置 32 共 9,248 个系数。离线把权重按 9 个卷积位置、4 个输出通道组、32 条 lane 和每 lane 8 个标量打包，让一个 warp 连续读取它需要的权重。插件沿用 TRT 的常量输入。

1. 每个线程块处理 16×8 个输出和全部 32 个通道。160×160 需要 10×20 = 200 个 block，每个 block 128 线程。原始 3×3 邻域逐点相加有 16×8×9 = 1,152 次像素引用。实际需要的输入区域是含 halo 的 18×10 个位置。该数量描述空间复用，不代表物理带宽降低 6.4 倍。
2. 用 `cp.async` 每次拷贝 16 字节至共享内存。越界部分填零，总暂存为 18×10×32×2 = 11,520 字节。对共享内存中的向量地址做异或排列，再用 `ldmatrix.x4` 按 MMA 片段读取。四个 warp 每个负责 8×4 个输出。每个卷积位置按通道分两次 `mma.sync.aligned.m16n8k16`。
3. 完成输入读取后复用同一块共享内存进行输出排列。残差支路提前加载 skip，每线程用 128 位向量合并写出。针对两种融合模式保留原来不同的舍入规则。每层 Tensor 指令数在改写前后均为 115,200。算法计算量与权重数不变。
4. 对不同分块做了短程筛选。每组 48 帧，对各 K 求中位数再相加。16×8、4 warp 为 75.41 µs，16×16、4 warp 为 76.04 µs，16×8、2 warp 为 75.37 µs。后两者寄存器开销由 70/84 升到 104/138。几十纳秒差别不足以判定优劣，保留较低寄存器开销的 4 warp 版本。另试将两个 80×80 深度卷积的每线程分块从 2×2 扩大到 4×2，跟踪中位数之和约从 44.42 升至 45.86 µs，未采用。短程筛选不计入第 6 节的正式成绩。

### 4.2 第一次写错在哪里

[第一版](evidence/ncu/validation/narrow.json.gz)把两类卷积都按 FP16 加偏置、SiLU 舍入到 FP16、再加残差处理。固定 21 张图有 27,953 个输出元素的位模式不同，检测总数从 91 变成 89。该结果被淘汰。

把 K6 与 K7 拆成原始和插件两套独立小图，固定每个输入的 FP16 HWC8 元素。原算子必须重新选到与整图相同的 tactic。第一张随机张量含 819,200 个输出值。K6 全部相同，K7 有 269,553 个不同。单独对比偏置精度、Sigmoid 实现、乘加顺序后，找到与两类原 tactic 匹配的计算路径。下式中 `a` 是 FP16 MMA 累加结果，`b` 是偏置，`s` 是残差。

```text
K6、K8     x = float(half(a + b))
           g = fma(0.5f, tanh.approx.f32(0.5f * x), 0.5f)
           out = half(x * g)

K7、K9     x = float(a) + float(b)
           g = fma(0.5f, tanh.approx.f32(0.5f * x), 0.5f)
           out = half(fma(x, g, float(s)))
```

只把偏置相加改成 FP32 仍有差异。在首个 K7 张量上，将最终 FMA 拆成两条分别舍入的 FP32 乘法和加法，仍有 121 个值不同。改为显式 `fmaf` 后归零。最终用[独立小图测试](../../../../tools/engine_plugins/check_narrow.py)对四个卷积各跑 4 个随机样本（固定种子 23）。每层 3,276,800 个输出，共 **13,107,200 个 FP16 元素逐位一致**，全部选中原来的 tactic。[四层原始报告](evidence/ncu/narrow-check.json)

### 4.3 SPPF 进一步缩短访存指令路径

K52 原版的 MIO 队列等待约 39%，线程块同步等待约 32%，DRAM 吞吐仅 13.59%。上轮已验证 64 位访存可加速。本次[128 位实现](../../../../tools/engine_plugins/sppf128.cu)让每线程处理 8 个 half，每对相邻线程共同覆盖同一空间位置的 16 个通道，合成一个 32 字节扇区。每块 800 线程，共 16 块。横向、纵向 max pool 仍按原始顺序执行，中心值保留在寄存器。共享内存用量增加到 36 KiB/块。单 lane 组的短测中位数约 7.58 µs，双 lane 组约 4.32 µs。保留双 lane 组。

## 5. 改写后再用 NCU 量一次

对合并版分别用 bus、zidane 做相同的 `none` 采集，共 334 次调用。另取两个版本、两张图、每种 64 帧的 CUPTI 轨迹。跨 256 帧核对发射顺序和资源签名，只有 K6、K7、K8、K9、K52 五处发生变化。[逐项对照](evidence/ncu/experiment/comparison.csv) · [合并版 bus](evidence/ncu/experiment/ncu-combo-bus/counters.csv.gz) · [合并版 zidane](evidence/ncu/experiment/ncu-combo-zidane/counters.csv.gz)

| 调用 | 跟踪均值 µs，基线 → 合并版 | L1 命中 % | L2 扇区数 | 实际占用 % | Tensor 活跃 % | 长记分板 % |
|---|---:|---:|---:|---:|---:|---:|
| K6 | 31.32 → 16.72 | 0.24 → 72.57 | 624,009 → 162,744 | 15.81 → 47.82 | 27.38 → 48.09 | 40.04 → 36.09 |
| K7 | 33.28 → 21.10 | 0.22 → 69.37 | 675,313 → 195,679 | 15.90 → 33.87 | 26.62 → 38.21 | 41.15 → 53.27 |
| K8 | 31.61 → 15.47 | 0.24 → 72.23 | 624,031 → 162,941 | 15.86 → 48.07 | 26.10 → 47.03 | 45.08 → 35.97 |
| K9 | 32.62 → 20.81 | 0.22 → 69.34 | 675,725 → 195,585 | 15.80 → 34.57 | 27.63 → 38.50 | 41.56 → 52.92 |
| K52 | 20.91 → 4.47 | 41.77 → 0.00 | 229,710 → 32,475 | 52.70 → 50.09 | 0 → 0 | 7.47 → 18.73 |

时间为两图共 128 帧的均值。其余列为 bus 的硬件实测。分别看每个层的变化比跨层平均百分比更有意义。

- **K6–K9 合计由 128.82 降至 74.10 µs，下降 42.5%。** 两图平均 L2 扇区数由 2,598,858 降至 717,290，降幅 72.4%。每次四层 DRAM 读取却从约 9.91 MB 变成 9.93 MB，几乎不变。全局加载请求的扇区数只降约 6.6%。片上复用、缓存路径和并发都改变了，单独减少显存读取无法解释收益。
- **K7 和 K9 的长记分板比例升高，耗时依旧下降。** 残差版本需额外取 skip，寄存器比普通版本多 14 个，实际占用率也较低。它们下一步值得比较残差读取提前量和共享内存排布。仅从比例上升无法断言等待的绝对时间增加。
- **K52 从 20.91 降到 4.47 µs。** 全局加载扇区从 51,200 降至 6,400，MIO 队列等待从 39.03% 降至 19.09%，发射活跃度从 3.08% 升至 15.06%。DRAM 读量仍为 204,928 字节。这里 L1 命中率降为零，与减少重复读取并不矛盾。K52 很短，跨多轮重放的百分比需保守解释。

## 6. 整图究竟省了多少

### 6.1 四组交替测速

同一时间段比较四个配置，每个输入四轮，按顺序表交替，保证每个配置在每张图的各个位置都出现一次。每个进程独立预热 1,200 ms，再测 1,000 次。P50 为合并样本的中位数，P95/P99 对升序数组取下标 `round((n−1)×p)`。吞吐取样本总数除以各进程正式测量的 wall time 之和。另对合并版独立预热 2,000 ms 后连续运行 10,000 次。42,000 条计时的 H2D 和 D2H 时长均为零。

| 配置 | 样本 | P50 ms | P95 ms | P99 ms | 最大 ms | ≥3 ms 次数 | 图/秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast，原始第三轮基线 | 8,000 | 2.96753 | 2.98804 | 2.99731 | 3.04639 | 53 | 337.32 |
| wide，上轮 SPPF 64 位 | 8,000 | 2.95837 | 2.98193 | 2.98706 | 2.99829 | 0 | 338.20 |
| narrow，只改四个窄卷积 | 8,000 | 2.91626 | 2.93677 | 2.94604 | 2.95728 | 0 | 343.02 |
| **combo，窄卷积 + SPPF 128 位** | **8,000** | **2.90186** | **2.92261** | **2.92871** | **2.97070** | **0** | **344.90** |
| combo，bus 长测 | 10,000 | 2.91797 | 2.93555 | 2.93945 | 2.94336 | 0 | 342.42 |

[完整计时](evidence/ncu/compute.csv.gz) · [分位数及差值](evidence/ncu/timings.json) · [每轮次序与结果](evidence/ncu/ncu-paired/runs.csv) · [命令和设备遥测](evidence/ncu/ncu-paired/results.json.gz) · [长测日志](evidence/ncu/combo-long.log.gz) · [输入与版本哈希](evidence/ncu/experiment/ncu-paired/inputs.json)

- 单独修改窄卷积，合并 P50 相对 fast 节省 51.27 µs。再换成 128 位 SPPF，合并 P50 进一步节省 14.40 µs。分位数差用于描述各组整体变化，不能反推任意一帧的精确节省量。
- **combo 相对 fast 节省 65.67 µs（2.21%），P99 减少 68.60 µs。** 逐对比较 8/8 更快，差值为 56.40–71.17 µs，差值中位数 66.525 µs。相对上轮 wide，合并 P50 节省 56.51 µs（1.91%），8/8 更快。相对 narrow，8/8 更快。
- 同一轮 fast 与 combo 在 GPU 利用率 ≥90% 的采样期间，SM 频率中位数分别为 1,867、1,860 MHz，整个实验观察到 54–73°C。未锁频。上一次 wide 的 2.92065 ms 与本批 wide 的 2.95837 ms 相差约 38 µs，展示了跨批环境漂移。比较收益应使用同批对照。
- 长测前一千帧中位数 2.91333 ms，末一千帧 2.93164 ms。合并版两项共 18,000 次都在 3 ms 以内。测速输入只覆盖两张图，长测只用 bus。部署进程、热状态、并发与驱动更新均可能改变尾部表现，当前结果无法保证每帧都满足硬实时要求。

### 6.2 输出是否一致

正确性统一对照最早的 `weights/yolo26m.fp16.engine`。每张图每个 Engine 执行两次，先确认可重复，再按原始顺序逐位比较完整 FP32 `[1,300,6]`，最后在 0.25 阈值下比较分数、类别、框坐标和行序。

| 合并版输入 | 图数 | FP32 元素数 | 位差异 | 检测结果 |
|---|---:|---:|---:|---:|
| [固定、变换及合成图](evidence/ncu/validation/combo.json.gz) | 21 | 37,800 | 0 | 91 个一致 |
| [COCO128](evidence/ncu/validation/combo-coco.json.gz) | 128 | 230,400 | 0 | 775 个一致 |
| 合计 | 149 | 268,200 | 0 | 866 个一致 |

[仅窄卷积的固定集](evidence/ncu/validation/narrow1.json.gz)和 [COCO128](evidence/ncu/validation/narrow1-coco.json.gz) 也全部一致。未测完整验证集 mAP。以上是对这些确定输入的位级回归验证，不代表所有可能输入、其他分辨率和其他 GPU 都有相同结果。

### 6.3 还有多少空间

从本批 2.90186 ms 到 2.8 ms，仍需节省 101.86 µs，即整图时间的 3.51%。前面逻辑 Roofline 的约 2.013 ms 仍只能作为比较参照。实测中 K6 的读量基本不变，时间却接近减半，已能看出单用 DRAM 容量或算力上限推导可达延迟的局限。

将合并版两张图的 128 帧 CUPTI 轨迹按每个 kernel 求均值，时长之和约 2,965.25 µs。若跟踪占比在正式测速时近似不变，可以按 Amdahl 定律估算局部需要多大改善。

| 区域 | 跟踪均值合计 | 占比 | 下一步判断 |
|---|---:|---:|---|
| K2、K13、K25 | 343.44 µs | 11.58% | 只靠三层需将其耗时缩短约 30.3%。先拆分输入读取、MMA 和输出融合做单层分块对照 |
| K14、K26 | 356.49 µs | 12.02% | Tensor 活跃已高。优先研究 K26 填充与边界工作量，预期仅靠分块难省出 100 µs |
| 新 K6–K9 | 74.10 µs | 2.50% | 检查残差取数、共享内存冲突与寄存器占用。即使消除整个区域也不足以独立达标 |
| K85 | 41.83 µs | 1.41% | 测生产者直接写进拼接切片，并审计其他分支有无新增复制 |
| 新 K52 | 4.47 µs | 0.15% | 继续优化的整图价值已很小 |

## 7. 使用和复现

### 7.1 本机直接加载已测版本

测速和发布候选统一使用 `artifacts/yolo26m-roofline/selected/` 下的两个文件。[实测版本完整 SHA-256](evidence/ncu/SHA256SUMS)。Engine 前缀 `644fb257`，动态库前缀 `f0d389d7`。该 Engine 在窄卷积插件中只序列化了输入数量，CUDA 实现在加载的库中。构建实验早期使用过错误的插件库，**不要加载父目录的 `libnarrow.so`**。请只加载下列配套库，并避免同时注册其他同名插件。应用默认路径未改。

```bash
set -e
selected=artifacts/yolo26m-roofline/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
(cd "$selected" && sha256sum -c SHA256SUMS)
/usr/local/TensorRT/bin/trtexec --loadEngine="$selected/combined.engine" \
  --staticPlugins="$selected/libcombined.so" --loadInputs=images:"$inputs/bus.bin" \
  --noDataTransfers --infStreams=1 --useCudaGraph --warmUp=1200 --iterations=1000 --duration=0
```

### 7.2 从已选第三轮图重新构建

先按[第三轮流程](sub3.md)准备 `optimized.onnx` 与 `fast.cache`。在本机 CUDA 11.8、TensorRT 8.6.1、sm_86 环境从仓库根目录运行。构建使用独立 cache，目录必须不存在。Python 需有 ONNX、NumPy，独立小图测试另需 TensorRT Python 包和可找到的 libcudart。

```bash
set -e
model=artifacts/yolo26m-sub3/selected
out=artifacts/reproduce-narrow
sh tools/engine_plugins/build_narrow.sh "$model" "$out"
PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python tools/engine_plugins/check_narrow.py \
  "$model" "$out/narrow.onnx" "$out/libcombined.so" "$out/narrow-check.json" --samples 4 --seed 23
verify=artifacts/inference-deep-dive/engine-validation
coco=artifacts/inference-deep-dive/yolo26m-engine-operators/coco128-images
for images in "$verify/fixtures" "$coco"; do
  .venv-export/bin/python tools/engine_validation/validate.py --runner "$verify/dump_outputs" \
    --fixtures "$images" --control weights/yolo26m.fp16.engine --candidate "$out/combined.engine" \
    --plugin "$out/libcombined.so" --output "$out/validation-${images##*/}"
done
```

[实际重建记录](evidence/ncu/rebuild/combined.build.json)中的 Engine 为 `9a5b0ebc`。重建库和 Engine 哈希与配对测速文件不同。改写后的 ONNX 相同，[重建 Inspector](evidence/ncu/rebuild/combined.layers.json.gz) 和 [测速版 Inspector](evidence/ncu/narrow-base.layers.json.gz) 逐字节一致。重建版也分别通过了[固定 21 图](evidence/ncu/validation/rebuild.json.gz)和 [COCO128](evidence/ncu/validation/rebuild-coco.json.gz) 检查。第 6 节性能数字仅属于实测配套版本。

### 7.3 离线复核与作图

归档读回只需 Python 3 标准库。脚本会核验调用数、顺序、相应输入哈希与单位，再从 raw 表重新比对。最后一条绘图命令额外使用 Matplotlib 和 Noto CJK 字体。

```bash
set -e
e=docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence
tmp=$(mktemp -d)
python3 tools/engine_profile/ncu_summary.py "$e/ncu/baseline" "$e/roofline" "$tmp/base"
cmp "$e/ncu/baseline/hotspots.csv" "$tmp/base/hotspots.csv"
cmp "$e/ncu/baseline/summary.json" "$tmp/base/summary.json"
python3 tools/engine_profile/compare_narrow.py "$e/ncu/experiment" "$tmp/test"
cmp "$e/ncu/experiment/comparison.csv" "$tmp/test/comparison.csv"
.venv-export/bin/python tools/engine_profile/plot_ncu.py "$e" "$tmp/hardware.png"
```

### 7.4 带权限重新采集

本机原始 `.ncu-rep` 在 `artifacts/yolo26m-roofline/ncu-{bus,zidane,cold,combo-bus,combo-zidane}/` 下。用 Nsight Compute 打开可检查 LaunchStats、Occupancy、Tensor Roofline 和逐项计数器。归档中提供 CSV 和报告哈希。如果换成新的 Engine，应先重新核对层与调用映射。下面重采相同的本机配置，目标目录由脚本新建。已具备计数器权限时直接执行。受限机器需在管理员授权后给采集命令额外加 `--auth sudo`，无需永久更改驱动权限。认证信息不写入脚本。

```bash
set -e
root=artifacts/yolo26m-roofline
model=artifacts/yolo26m-sub3/selected
inputs=artifacts/grouped-topk-IAqxawtr/inputs
run=$(mktemp -d artifacts/ncu-check.XXXXXXXX)
for im in bus zidane; do
  python3 tools/engine_profile/capture_ncu.py "$root/kernel_trace" "$model/fast.engine" \
    "$inputs/$im.bin" "$model/libyolo.so" "$run/ncu-$im"
  python3 tools/engine_profile/capture_ncu.py "$root/kernel_trace" "$root/narrow-base.engine" \
    "$inputs/$im.bin" "$root/libcombined.so" "$run/ncu-combo-$im"
done
python3 tools/engine_profile/capture_ncu.py "$root/kernel_trace" "$model/fast.engine" \
  "$inputs/bus.bin" "$model/libyolo.so" "$run/ncu-cold" --cache-control all
for tag in bus zidane cold; do
  python3 tools/engine_profile/join_ncu.py "$run/ncu-$tag/counters.csv" "$root/analysis/kernels.csv" \
    "$root/analysis/layers.csv" "$run/ncu-$tag/measured.csv"
done
```

### 7.5 独立跟踪、测速和合并

下列命令沿用 7.4 的变量与本轮留存的实验文件。按实测清单中的文件哈希校验。如果更换二进制、改动 launch 或交换其他层，先复核映射，禁止直接套入原来的编号。

```bash
set -e
for im in bus zidane; do
  YOLO_TRACE_REQUESTS=64 "$root/kernel_trace" "$model/fast.engine" "$inputs/$im.bin" \
    "$run/final-fast-$im.tsv" graph "$model/libyolo.so"
  YOLO_TRACE_REQUESTS=64 "$root/kernel_trace" "$root/narrow-base.engine" "$inputs/$im.bin" \
    "$run/final-combo-$im.tsv" graph "$root/libcombined.so"
done
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
python3 "$exp/bench.py" --engine fast "$model/fast.engine" --engine wide "$model/fast.engine" \
  --engine narrow "$root/narrow-base.engine" --engine combo "$root/narrow-base.engine" \
  --plugin fast "$model/libyolo.so" --plugin wide "$root/libwide.so" \
  --plugin narrow "$root/libnarrow1.so" --plugin combo "$root/libcombined.so" \
  --bus "$inputs/bus.bin" --zidane "$inputs/zidane.bin" --warmup-ms 1200 --iterations 1000 \
  --output "$run/ncu-paired"
python3 tools/engine_profile/ncu_summary.py "$run" "$exp/evidence/roofline" "$run/base" --archive
python3 tools/engine_profile/compare_narrow.py "$run" "$run/comparison" --archive
```

完整报告记录了固定输入下的实验结果。再次测试时需保留失败的候选、原始时间、输入版本及独立正确性记录。仅在同一环境和相同精度要求下做配对比较。
