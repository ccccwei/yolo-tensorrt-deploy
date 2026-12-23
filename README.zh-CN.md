<p align="center">
  <img src="docs/assets/logo.svg" alt="YOLO TensorRT Deploy logo" width="80" height="80">
</p>

<h1 align="center">YOLO TensorRT Deploy</h1>

<p align="center">
  从简洁部署到极致速度
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

YOLO26m 的 C++ / TensorRT / CUDA 部署与性能优化代码库。从单文件 baseline 开始，逐步演进到 CUDA 融合前后处理、Pinned Memory、异步流水线、CUDA Graph、注册原图内存与 Grouped TopK。

## 版本与实测（RTX 3060 · YOLO26m）

| 版本 | 核心改动 | 请求 P50 | 相对 01 |
| --- | --- | ---: | ---: |
| [01 基础版](src/01_baseline/) | CPU 前后处理 + TensorRT 推理 | 4.547 ms | 1.00× |
| [02 CUDA 前后处理](src/02_cuda_prepost/) | CUDA 融合前处理；可选 GPU 后处理 | 3.802 ms | 1.20× |
| [03 Pinned Memory](src/03_pinned_memory/) | 复用页锁定传输缓冲区 | 3.861 ms | 1.18× |
| [04 异步流水线](src/04_async_pipeline/) | 双槽独立 context / stream 重叠执行 | 6.330 ms | 0.72× |
| [05 CUDA Graph](src/05_cuda_graph/) | 捕获 H2D → 前处理 → TensorRT → D2H | 3.630 ms | 1.25× |
| [06 完整 Graph](src/06_full_graph/) | 将 GPU 后处理一并纳入 CUDA Graph | 3.640 ms | 1.25× |
| [07 Graph 流水线](src/07_graph_pipeline/) | 完整 Graph 结合双槽流水线 | 6.528 ms | 0.70× |
| [08 前处理映射表](src/08_preprocess_maps/) | 预计算 1D 双线性插值坐标表 | 3.627 ms | 1.25× |
| [09 注册原图内存](src/09_registered_input/) | `cudaHostRegister` 省掉 CPU staging 拷贝 | 3.519 ms | 1.29× |
| [10 分阶段 Stream](src/10_split_streams/) | 单 context 拆分 H2D / Compute / D2H 流 | 7.151 ms | 0.64× |
| [11 Grouped TopK](tools/grouped_topk.py) | ONNX TopK 模型图改写（配合 09 运行） | 3.484 ms | 1.31× |

> 测试条件：RTX 3060、CUDA 11.8、TensorRT 8.6.1、FP16（FP32 输入输出）、`640×640`、Batch 1，每配置 6,000 条样本。双槽版本（04/07/10）的单请求延迟包含槽内等待时间，吞吐与全部原始 CSV 见 [docs/benchmarks/rtx3060-yolo26m-2026-10-15](docs/benchmarks/rtx3060-yolo26m-2026-10-15/README.md)。

## 快速开始

**环境依赖**：NVIDIA GPU 及驱动、C++17、CMake 3.24+、CUDA 11.8+、TensorRT 8.6.x、OpenCV 3.4+（`core`、`imgproc`、`imgcodecs`）；导出 ONNX 另需 Python 3.10 与 `uv`。

```bash
git clone https://github.com/ccccwei/yolo-tensorrt-deploy.git
cd yolo-tensorrt-deploy

# 1. 下载官方权重并导出静态 ONNX
uv venv .venv-export --python 3.10
uv pip install --python .venv-export/bin/python -r tools/export-requirements.txt
.venv-export/bin/python tools/export_onnx.py yolo26m.pt

# 2. 在目标 GPU 上构建 FP16 Engine
sh tools/build_engine.sh weights/yolo26m.onnx

# 3. 编译全部 10 个推理程序
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset release -j

# 4. 运行基础版（输出保存在 results/<版本目录>/）
./build/release/src/yolo_baseline weights/yolo26m.fp16.engine images 1000 200
```

若 TensorRT 不在 `/usr/local/TensorRT`，导出与配置时分别指定 `TRTEXEC=/path/to/trtexec` 和 `-DTensorRT_ROOT=/path/to/TensorRT`。

## 运行与测试

各程序统一参数格式为 `ENGINE IMAGE_FOLDER [ITERATIONS] [WARMUP] [开关...]`（重复运行会覆盖同名 CSV 与标框图）：

```bash
./build/release/src/yolo_cuda_prepost     weights/yolo26m.fp16.engine images 1000 200 0    # GPU_POST: 0|1
./build/release/src/yolo_pinned_memory    weights/yolo26m.fp16.engine images 1000 200
./build/release/src/yolo_async_pipeline   weights/yolo26m.fp16.engine images 1000 200 2    # SLOTS: 1|2
./build/release/src/yolo_cuda_graph       weights/yolo26m.fp16.engine images 1000 200 1    # GRAPH: 0|1
./build/release/src/yolo_full_graph       weights/yolo26m.fp16.engine images 1000 200 1    # GRAPH: 0|1
./build/release/src/yolo_graph_pipeline   weights/yolo26m.fp16.engine images 1000 200 2 1  # SLOTS GRAPH
./build/release/src/yolo_preprocess_maps  weights/yolo26m.fp16.engine images 1000 200 1    # MAPS: 0|1
./build/release/src/yolo_registered_input weights/yolo26m.fp16.engine images 1000 200 1    # REGISTERED: 0|1
./build/release/src/yolo_split_streams    weights/yolo26m.fp16.engine images 1000 200 2 1  # SLOTS(1-4) SPLIT(0|1)
```

运行单元测试与集成测试：

```bash
ctest --test-dir build/release --output-on-failure
python3 tests/basic_integration.py    --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
python3 tests/series_integration.py   --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
python3 tests/advanced_integration.py --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
```

## 说明与限制

- 仅支持静态 Batch 1、`640×640` 的 YOLO26 检测模型：FP32 线性输入 `images [1, 3, 640, 640]`、输出 `output0 [1, 300, 6]`（Engine 内部支持 FP16）。
- 当前验证环境为 TensorRT 8.6.x，暂不支持 TensorRT 10+、动态尺寸、多 Batch、分割与姿态模型。
- 模型权重及 `images/` 中的两张示例图来自 [Ultralytics](https://github.com/ultralytics/ultralytics)。
