# 用 CUPTI 对齐 TensorRT Kernel 时间线

[出口投影与 2.4 ms 实验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/pipeline.md)使用 [pipeline.py](pipeline.py) 核对三轮配对、两次长测与五个版本的双图 CUPTI 轨迹，并对照 SASS 和数值回归。运行 `python3 tools/engine_profile/pipeline.py docs/inference-deep-dive/experiments/yolo26m-engine-operators/evidence/pipeline 新目录` 即可离线复算。

[多尺度融合的离线复核](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/multiscale.md)用 [multiscale.py](multiscale.py) 读取 159 和 143 次调用的两版轨迹、上一轮硬件计数和新版插件反汇编。新版 HMMA 计数为静态估算。[check_timings.py](check_timings.py) 按归档的单次耗时重算两组对照和长测的分位数。

[卷积与跨分支融合实验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/projections.md)用 [projection_counters.py](projection_counters.py) 分别对齐 167 和 159 次启动的引擎，检查 NCU、CUPTI 与测试清单的一致性。报告末尾附离线复核命令。

[硬件计数器对照实验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/nsight-compute.md)包含两个输入、清缓存对照、卷积和 SPPF 插件变化。用 [ncu_summary.py](ncu_summary.py) 重算基线热点，[compare_narrow.py](compare_narrow.py) 校验两个版本的调用并比较计数器。[selector_trial.py](selector_trial.py) 用于独立测试受限的 tactic 切换，非目标层变化时会拒绝输出 Engine。

完整流程见 [YOLO26m Roofline 实测与复现](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/roofline.md)。`sh tools/engine_profile/run_roofline.sh 新目录` 会依次复测、跟踪、校准、建表和尝试采集 Nsight Compute 计数器。最后阶段若遇到 `ERR_NVGPUCTRPERM` 将返回非零，前面的实测与逻辑分析仍然保留。该脚本不修改驱动权限。

默认保持四帧采样。设置 `YOLO_TRACE_REQUESTS=32` 可增加到 32 帧，接受范围为 1–256。独立的 `ncu` 模式以 `-` 作为第三个参数，停用自身的 CUPTI Activity，使用 profiler start/stop API 标记预热后的一次 enqueue。仅在 Nsight Compute 配合 `--profile-from-start off` 时采集该窗口的计数器。

此探针使用 CUDA 11.8 的 `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` 和 `CUpti_ActivityKernel8`。输入为二进制 FP32、线性 `[1,3,640,640]` 张量和静态 YOLO26m Engine。输入只传到 GPU 一次，输出缓冲区常驻显存。先普通执行一次，然后按选定模式预热 24 次，采集四次逐请求同步执行的 kernel activity。每次采集以 `cuptiGetTimestamp` 和同步边界定位，单独输出 grid/block、寄存器数、静态与动态共享内存，以及 GPU 起止时间。

```bash
out=artifacts/inference-deep-dive/yolo26m-engine-operators
sh tools/engine_profile/build.sh "$out/kernel_trace"
"$out/kernel_trace" artifacts/yolo26m-2026-10-15/engines/control.engine \
    artifacts/grouped-topk-IAqxawtr/inputs/bus.bin "$out/control-kernels.tsv" graph
python3 tools/engine_profile/summarize.py "$out/control-kernels.tsv" "$out/control-kernels.json"
```

`graph` 通过 `cudaGraphLaunch` 重放捕获的 Engine。`enqueue` 模式逐次调用 `enqueueV3`。运行外部插件版时，在最后一个参数之后追加插件库绝对路径。输出文件请使用新路径。示例中的输入可通过项目已有的 [prepare_input.cpp](../../docs/benchmarks/rtx3060-grouped-topk-2026-09-14/prepare_input.cpp) 和 [复现说明](../../docs/benchmarks/rtx3060-grouped-topk-2026-09-14/README.md) 准备，同一次对照对两边复用同一份二进制输入。

汇总将同名 kernel 在四次请求中的 GPU 执行时间相加后除以四。多个 TensorRT 层可能调用同名 kernel，算子归属还需要 Engine Inspector 和逐层 profile。每个请求的 `active_union_us` 合并所有 stream 中重叠的 kernel 区间。`inter_kernel_gap_us` 表示该请求首个 kernel 开始与最后一个 kernel 结束之间，没有 kernel activity 记录的总时长。此时间线记录 kernel，并另存以 `.copies.tsv` 结尾的 memcpy 表（含传输类型和字节）。排队、同步、其他进程与 CPU 活动需要其他观测。访存等待发生在 kernel 内部时计入活动时长，独立的 DRAM/warp 硬件计数器才能区分其原因。

CUPTI activity 会扰动执行时间。请求延迟和推理吞吐以独立、关闭 profiler 的基准为准，四次追踪仅用于研究调度和热点。
