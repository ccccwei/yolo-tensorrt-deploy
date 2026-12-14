# 四次稳态推理的 GPU kernel 时间线

用 CUDA 11.8 CUPTI Activity 记录 RTX 3060 执行原模型及两个颈部 Resize → Concat 融合点的情况。相同 `bus.bin` 输入、FP32 IO、CUDA Graph 重放、每次请求结束同步。预热 24 次后观察四次请求。每条记录包含 GPU 起止时间、stream、correlation ID、grid/block、寄存器数、共享内存和 kernel 名称。探针检查了 CUPTI 记录丢弃数，两个进程均为零。层级计时、这些活动追踪和无 profiler 基准分别运行。复现方法见[探针说明](../../../../tools/engine_profile/README.md)，完整记录见[原 Engine](kernel-control.tsv.gz)、[融合 Engine](kernel-fused.tsv.gz) 和[汇总及哈希](kernel-activity.json)。

| 从 trace 读取的数值 | 原 Engine | 融合 Engine |
|---|---:|---:|
| 每次请求 kernel 数（四次均相同） | 211 | 203 |
| 首个 kernel 开始至最后一个 kernel 结束，四次范围 | 3489.5–3497.6 µs | 3493.4–3497.1 µs |
| 此区间中没有本进程 kernel 活动的总时长，四次范围 | 18.7–19.4 µs | 16.9–17.3 µs |
| 名称含 `xmma` 的 kernel，平均每请求调用数与耗时和 | 104 次，2678.3 µs | 104 次，2678.5 µs |
| cuTENSOR `permutationKernel`，平均每请求调用数与耗时和 | 24 次，268.4 µs | 22 次，214.8 µs |
| `genericReformat`，平均每请求调用数与耗时和 | 13 次，35.9 µs | 12 次，34.1 µs |
| 明确标为 Resize 的 kernel，平均每请求调用数与耗时和 | 原生最近邻 2 次，28.9 µs | 融合 Resize + Concat 2 次，80.3 µs |

原 Engine 四次请求内约 77% 的 kernel 累计时间落在名含 `xmma` 的矩阵乘和卷积 kernel 上。四次记录中每次请求内部 kernel 空档共约 19 µs；这给出了消除这些已观测空档的收益上限。GPU 执行 kernel 的区间内部也可能在等待数据，单看“kernel 忙”无法算出其中的等待比例。明确分类的 CUDA Memcpy Activity 在四次观测窗口均为零，TensorRT 同时运行了数据重排和复制 kernel，它们的内存工作计在 kernel 时间内。汇总对重叠的活动区间取并集以计算空档，累加 kernel 自身时长时保留每条记录。

融合 kernel 直接复制 FP16 位模式。对于边长 `s` 的粗特征图，每个空间点读入 512 个 FP16，四个细图位置各读 512 个 FP16，再各写 1024 个 FP16，源码对应的逻辑读写量为 `s² × 512 × 2 × (1 + 4 + 8)` 字节。实际捕获的 grid 分别为 400 和 1600 个 block，每个 block 有 128 个线程。

| 粗特征图 | 每请求逻辑读写量 | 四次平均 kernel 时间 | 逻辑数据率 |
|---|---:|---:|---:|
| 20 × 20 | 5,324,800 B | 15.305 µs | 347.9 GB/s |
| 40 × 40 | 21,299,200 B | 65.004 µs | 327.7 GB/s |

这个数据率等于源码逻辑字节数除以 kernel GPU 时间。缓存命中、DRAM 事务粒度和写回都会影响实际外存流量。GPU 的 DRAM 吞吐及 warp 停顿原因仍需硬件计数器确认。融合版去掉了 8 次 kernel 启动，同时承担了两次拼接的写出；判断整个 Engine 快了多少，应使用关闭 CUPTI 的独立重复测速。

名称分组来自执行符号，同一个符号可以服务不同 TensorRT 层。卷积矩阵乘可同时受计算和访存制约；要制定单层优化，以层 profile、Inspector 中的布局和此处 kernel 时间线联合定位。
