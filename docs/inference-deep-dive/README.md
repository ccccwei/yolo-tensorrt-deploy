# 一张图片如何变成检测框

> 从 YOLO ONNX、TensorRT Engine，到 CPU / GPU 执行和检测结果的全过程。

## 目标

沿着一张图片的数据流，尽可能细致地回答：数据是什么、放在哪里、谁在处理、怎样计算、什么时候发生、为什么耗时，以及哪些成本可以减少。

本专题独立于已有的 [01–11 优化系列](../notes/README.md)。先解释基础版的全过程，再用优化版对照实际发生的变化。

## 阅读与工作入口

- [出口投影与 2.4 ms 实验](experiments/yolo26m-engine-operators/pipeline.md)，纯推理 **P50 2.35620 ms，P99 2.38672 ms**。149 张图片输出逐位一致，附 28 次超时的分布和 10,000 次长测。
- [多尺度分支、卷积与注意力](experiments/yolo26m-engine-operators/multiscale.md)，该轮纯推理 P50 为 **2.51099 ms**，P99 为 2.54163 ms，149 张图片的原始输出逐位一致。
- [卷积与跨分支融合](experiments/yolo26m-engine-operators/projections.md)，该轮纯推理 P50 为 **2.66748 ms**，含两轮配对实验和 10 段子图的逐位校验。
- [Nsight Compute 实测与窄卷积优化](experiments/yolo26m-engine-operators/nsight-compute.md)，含实测显存流量、Tensor 管线、warp 等待、四组测速和逐位回归。
- [Roofline、逐层与 GPU 资源分析](experiments/yolo26m-engine-operators/roofline.md)，含 154 层与 167 个 kernel 的对应、本机算力及带宽校准。
- [YOLO26m 的 3 ms 纯推理实验](experiments/yolo26m-engine-operators/sub3.md)，含四项优化的层级对照、运行方式和 42,000 次 GPU 计时。
- [注意力 QKV 融合与纯推理复测](experiments/yolo26m-engine-operators/qkv-pack.md)，含第 10、22 层的数据布局、插件实现、精度验证与配对测速。
- [YOLO26m 检测模型的结构与计算路径](yolo26m-architecture.md)，含 24 层拓扑、子模块展开和检测框坐标手算。
- [RTX 3060 上的模型算子、融合与实测](experiments/yolo26m-engine-operators/README.md)：从逐层耗时和 kernel 轨迹定位热点，比较不同 Engine，并检查原始输出。
- [详细提纲](outline.md)：从文件格式、数学运算到线程调度、GPU kernel 和时间归因。
- [实验记录约定](experiments/README.md)：保存命令、环境、测量边界、证据和未解决的问题。
- 基础代码：[01_baseline/main.cpp](../../src/01_baseline/main.cpp)。
- 对照代码：[09_registered_input/main.cpp](../../src/09_registered_input/main.cpp)。
- 导出与构建：[export_onnx.py](../../tools/export_onnx.py)、[build_engine.sh](../../tools/build_engine.sh)。

## 固定研究对象

初始代码基线为 `c791e36`。计划沿用本项目已经验证的 YOLO26m、静态输入 640 × 640、Batch 1、TensorRT 8.6.1 / CUDA 11.8 和 RTX 3060。

实际实验仍需重新记录环境、构建参数及模型、Engine 哈希，不能仅凭名称认定产物相同。CPU 拓扑、OpenCV 构建选项与线程配置也应纳入记录。

分别研究四个阶段，禁止混用耗时：

1. **离线构建**：ONNX 读取到 Engine 文件生成。
2. **程序启动**：Engine 加载、context / stream / 缓冲区创建等。
3. **首次推理**：第一次请求中的初始化与执行行为。
4. **稳态推理**：预热完成后的重复请求；另列包含读图、解码和输出的完整文件处理路径。

## 深度与证据要求

每个重要步骤都说明输入输出形状、类型、布局、内存位置、计算公式、数据访问、资源生命周期和上下游依赖。必要时深入到 CPU 汇编、GPU 指令、缓存和硬件计数器。

对 CPU，研究线程在逻辑 CPU 上的运行、迁移、阻塞与唤醒，并结合函数栈和热点指令解释工作内容。对 GPU，研究 kernel、block、warp 与硬件执行资源的关系。不承诺还原所有硬件核心每一个时钟周期的完整活动。

正文明确区分：

- **源码事实**：可以定位到当前实现或版本匹配的源码。
- **文档说明**：注明来源与适用版本。
- **实测观察**：关联原始记录、命令和测量条件。
- **待验证解释**：说明假设、替代原因及验证方法。

观察到等待、空闲或较低利用率，不直接判为“浪费”。判断必须结合依赖关系、请求的关键路径以及对照实验中实际减少的总耗时。

## 当前状态

[出口投影与 2.4 ms 实验](experiments/yolo26m-engine-operators/pipeline.md)单独测了 model.2 和 model.4 两个出口，再叠加金字塔、3×3 卷积、注意力与四处 40×40 投影优化。GPU 调用从 143 次降至 136 次。同批 P50 从 2.50684 降到 2.35620 ms，实测吞吐 423.97 图/秒。

[多尺度融合](experiments/yolo26m-engine-operators/multiscale.md)进一步减少 16 次 GPU 调用，改写八个卷积和两处 Softmax。与上一轮同批比较，纯推理 P50 从 2.66553 降到 2.51099 ms，实测吞吐 398.14 图/秒。新版硬件计数器受限，逐核分析依据为 CUPTI 时间和插件反汇编。

[跨分支融合](experiments/yolo26m-engine-operators/projections.md)把上采样和跳连合入后续卷积，消除了两处重复的矩阵运算。与上一版同批对照，纯推理 P50 从 2.90210 降到 2.66748 ms，P99 从 2.93274 降到 2.69727 ms。

[硬件计数器实测](experiments/yolo26m-engine-operators/nsight-compute.md)发现 model.2 四个窄卷积有较多数据依赖等待。改写窄卷积和 SPPF 后，同批纯推理 P50 从 2.96753 降到 2.90186 ms，P99 从 2.99731 降到 2.92871 ms。149 张图的原始输出逐位一致。

更早的三轮模型级实验保留在以下记录中。[第一轮](experiments/yolo26m-engine-operators/README.md)分析计算量、逐层时间和 kernel 轨迹，优化检测头和拼接。[第二轮](experiments/yolo26m-engine-operators/qkv-pack.md)优化注意力输入布局。[第三轮](experiments/yolo26m-engine-operators/sub3.md)改写 C3k2 旁路，并融合首层、分类头深度卷积与 SPPF。与第二轮同批对照，纯推理 P50 从 3.19678 ms 降至 2.94409 ms。149 个输入的原始输出与初始 Engine 逐位相同。第三轮版本的三批正式测试共 26,000 次，其中 37 次达到或超过 3 ms。
