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

YOLO26m 的 C++ / TensorRT / CUDA 部署与性能优化代码库。从单文件 baseline 开始，逐步演进到 CUDA 融合前处理、Pinned Memory、双缓冲异步流水线、CUDA Graph 与检测头 Grouped TopK 改写。

## 版本与实测（RTX 3060 · YOLO26m）

| 版本 | 核心改动 | 请求 P50 | 说明 |
| --- | --- | ---: | --- |
| [01 基础版](src/01_baseline/) | CPU 前后处理 + TensorRT 推理 | 4.547 ms | 1.00× 基线 |
| [02 CUDA 前后处理](src/02_cuda_prepost/) | CUDA 融合前处理；可选 GPU 后处理 | 3.802 ms | 相对 01 为 1.20× |
| [03 Pinned Memory](src/03_pinned_memory/) | 复用页锁定传输缓冲区 | 3.861 ms | 相对 01 为 1.18× |
| [04 异步流水线](src/04_async_pipeline/) | 双槽独立 context / stream 重叠执行 | 6.330 ms | 吞吐提升，单张延迟含槽内等待 |
| [05 CUDA Graph](src/05_cuda_graph/) | 捕获 H2D → 前处理 → TensorRT → D2H | 3.630 ms | 相对 01 为 1.25× |
| [06 Grouped TopK](tools/grouped_topk.py) | ONNX 检测头 TopK 分组改写（配合 05 运行） | 3.628 ms | 同程序配对较原版 3.661 ms 少 32.7 µs |

> 测试条件：RTX 3060、CUDA 11.8、TensorRT 8.6.1、FP16（FP32 输入输出）、`640×640`、Batch 1，每配置 6,000 条样本。原始数据见 [01–05 统一实测](docs/benchmarks/rtx3060-yolo26m-2026-10-15/README.md) · [05 与 06 Grouped TopK 配对实测](docs/benchmarks/rtx3060-yolo26m-06-grouped-topk/README.md)。

## 快速开始

**环境依赖**：NVIDIA GPU 及驱动、C++17、CMake 3.24+、CUDA 11.8+、TensorRT 8.6.x、OpenCV 3.4+（`core`、`imgproc`、`imgcodecs`）；导出 ONNX 与 Grouped TopK 改写另需 Python 3.10 与 `uv`。

```bash
git clone https://github.com/ccccwei/yolo-tensorrt-deploy.git
cd yolo-tensorrt-deploy

# 1. 下载官方权重并导出静态 ONNX
uv venv .venv-export --python 3.10
uv pip install --python .venv-export/bin/python -r tools/export-requirements.txt
.venv-export/bin/python tools/export_onnx.py yolo26m.pt

# 2. 在目标 GPU 上构建 FP16 Engine
sh tools/build_engine.sh weights/yolo26m.onnx

# 3. 编译全部 5 个推理程序
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset release -j

# 4. 运行基础版（输出保存在 results/<版本目录>/）
./build/release/src/yolo_baseline weights/yolo26m.fp16.engine images 1000 200
```

若 TensorRT 不在 `/usr/local/TensorRT`，导出与配置时分别指定 `TRTEXEC=/path/to/trtexec` 和 `-DTensorRT_ROOT=/path/to/TensorRT`。

## 运行与测试

各程序统一参数格式为 `ENGINE IMAGE_FOLDER [ITERATIONS] [WARMUP] [开关...]`（重复运行会覆盖同名 CSV 与标框图）：

```bash
./build/release/src/yolo_cuda_prepost   weights/yolo26m.fp16.engine images 1000 200 0  # GPU_POST: 0|1
./build/release/src/yolo_pinned_memory  weights/yolo26m.fp16.engine images 1000 200
./build/release/src/yolo_async_pipeline weights/yolo26m.fp16.engine images 1000 200 2  # SLOTS: 1|2
./build/release/src/yolo_cuda_graph     weights/yolo26m.fp16.engine images 1000 200 1  # GRAPH: 0|1

# 06 Grouped TopK 改写 ONNX（再用 build_engine.sh 构建并交给 yolo_cuda_graph 运行）
.venv-export/bin/python tools/grouped_topk.py weights/yolo26m.onnx weights/yolo26m.grouped.onnx --groups 8
```

运行单元测试与集成测试：

```bash
ctest --test-dir build/release --output-on-failure
.venv-export/bin/python tests/test_grouped_topk.py -v
python3 tests/basic_integration.py  --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
python3 tests/series_integration.py --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
```

## 说明与限制

- 仅支持静态 Batch 1、`640×640` 的 YOLO26 检测模型：FP32 线性输入 `images [1, 3, 640, 640]`、输出 `output0 [1, 300, 6]`（Engine 内部支持 FP16）。
- 当前验证环境为 TensorRT 8.6.x，暂不支持 TensorRT 10+、动态尺寸、多 Batch、分割与姿态模型。
- 模型权重及 `images/` 中的两张示例图来自 [Ultralytics](https://github.com/ultralytics/ultralytics)。
