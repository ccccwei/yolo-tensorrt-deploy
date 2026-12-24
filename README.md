<p align="center">
  <img src="docs/assets/logo.svg" alt="YOLO TensorRT Deploy logo" width="80" height="80">
</p>

<h1 align="center">YOLO TensorRT Deploy</h1>

<p align="center">
  From simple deployment to peak performance
</p>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

A C++ / TensorRT / CUDA deployment and optimization series for YOLO26m — progressing from a single-file baseline to fused CUDA preprocessing, pinned memory, double-buffered async pipelines, CUDA Graph, and ONNX Grouped TopK.

## Versions & Benchmarks (RTX 3060 · YOLO26m)

| Version | Focus | Request P50 | Notes |
| --- | --- | ---: | --- |
| [01 Baseline](src/01_baseline/) | CPU pre/postprocessing + TensorRT inference | 4.547 ms | 1.00× baseline |
| [02 CUDA Pre/Post](src/02_cuda_prepost/) | Fused CUDA preprocessing; optional GPU postprocessing | 3.802 ms | 1.20× vs 01 |
| [03 Pinned Memory](src/03_pinned_memory/) | Reusable page-locked host buffers | 3.861 ms | 1.18× vs 01 |
| [04 Async Pipeline](src/04_async_pipeline/) | Two independent slots overlapping requests | 6.330 ms | Higher throughput, includes in-slot wait |
| [05 CUDA Graph](src/05_cuda_graph/) | Capture H2D → preprocess → TensorRT → D2H | 3.630 ms | 1.25× vs 01 |
| [06 Grouped TopK](tools/grouped_topk.py) | ONNX TopK rewrite (paired test with 05) | 3.628 ms | −32.7 µs vs 05 control (3.661 ms) |

> RTX 3060, CUDA 11.8, TensorRT 8.6.1, FP16 engine with FP32 I/O (`640×640`, batch 1), 6,000 samples per configuration. Raw CSVs: [01–05 unified cohort](docs/benchmarks/rtx3060-yolo26m-2026-10-15/README.md) · [05 vs 06 Grouped TopK paired test](docs/benchmarks/rtx3060-yolo26m-06-grouped-topk/README.md).

## Quick Start

**Requirements:** NVIDIA GPU, C++17, CMake 3.24+, CUDA 11.8+, TensorRT 8.6.x, OpenCV 3.4+ (`core`, `imgproc`, `imgcodecs`). ONNX export and Grouped TopK additionally require Python 3.10 and `uv`.

```bash
git clone https://github.com/ccccwei/yolo-tensorrt-deploy.git
cd yolo-tensorrt-deploy

# 1. Export ONNX (downloads yolo26m.pt into weights/)
uv venv .venv-export --python 3.10
uv pip install --python .venv-export/bin/python -r tools/export-requirements.txt
.venv-export/bin/python tools/export_onnx.py yolo26m.pt

# 2. Build FP16 TensorRT engine on the target GPU
sh tools/build_engine.sh weights/yolo26m.onnx

# 3. Build all 5 C++ executables
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset release -j

# 4. Run baseline inference (results saved to results/<version>/)
./build/release/src/yolo_baseline weights/yolo26m.fp16.engine images 1000 200
```

If TensorRT is not installed under `/usr/local/TensorRT`, pass `TRTEXEC=/path/to/trtexec` to `build_engine.sh` and `-DTensorRT_ROOT=/path/to/TensorRT` to CMake.

## Usage & Tests

All executables follow `ENGINE IMAGE_FOLDER [ITERATIONS] [WARMUP] [SWITCHES...]`:

```bash
./build/release/src/yolo_cuda_prepost   weights/yolo26m.fp16.engine images 1000 200 0  # GPU_POST: 0|1
./build/release/src/yolo_pinned_memory  weights/yolo26m.fp16.engine images 1000 200
./build/release/src/yolo_async_pipeline weights/yolo26m.fp16.engine images 1000 200 2  # SLOTS: 1|2
./build/release/src/yolo_cuda_graph     weights/yolo26m.fp16.engine images 1000 200 1  # GRAPH: 0|1

# 06 Grouped TopK ONNX rewrite (then build engine & run with yolo_cuda_graph)
.venv-export/bin/python tools/grouped_topk.py weights/yolo26m.onnx weights/yolo26m.grouped.onnx --groups 8
```

Run unit and integration tests:

```bash
ctest --test-dir build/release --output-on-failure
.venv-export/bin/python tests/test_grouped_topk.py -v
python3 tests/basic_integration.py  --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
python3 tests/series_integration.py --bin-dir build/release/src --engine weights/yolo26m.fp16.engine --images images
```

## Scope & Limitations

- Supports static YOLO26 detection engines only: FP32 linear input `images [1, 3, 640, 640]` and output `output0 [1, 300, 6]` (internal FP16 compute supported).
- Validated on TensorRT 8.6.x; TensorRT 10+, dynamic shapes, batch > 1, segmentation, and pose are not supported.
- Weights and sample images in `images/` come from [Ultralytics](https://github.com/ultralytics/ultralytics).
