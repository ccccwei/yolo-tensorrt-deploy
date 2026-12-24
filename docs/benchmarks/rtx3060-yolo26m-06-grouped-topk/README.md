# RTX 3060 · 05_cuda_graph + Grouped TopK 对照实测

使用同一份 `yolo_cuda_graph`（`GRAPH=1`）程序，分别加载原版 `control.engine`（SHA-256 前 8 位 `b7cd6ed8`）与 8 组分组版 `grouped.engine`（SHA-256 前 8 位 `a3eabc58`，由 `tools/grouped_topk.py --groups 8` 改写）。

## 测试条件

- GPU：NVIDIA GeForce RTX 3060（驱动 525.147.05），CUDA 11.8，TensorRT 8.6.1，Release。
- 模型：YOLO26m FP16（FP32 输入输出，静态 `640×640`，Batch 1）。
- 样本：`bus.jpg`、`zidane.jpg`，每轮每图预热 200 次、正式测 1,000 次，按 `r1: control→grouped`、`r2: grouped→control`、`r3: control→grouped` 交替跑 3 轮，每版合并 6,000 条记录。
- 指标：单张请求 `total_ms`（从 CPU 准备输入到 CPU 后处理出框），合并排序后按最近秩取 P50。

## 实测结果

| 轮次 | 每版样本数 | 原版 P50 (ms) | 分组版 P50 (ms) | 分组版少用 (µs) |
| --- | ---: | ---: | ---: | ---: |
| 第 1 轮 | 2,000 | 3.648931 | 3.637864 | 11.067 |
| 第 2 轮 | 2,000 | 3.654384 | 3.596996 | 57.388 |
| 第 3 轮 | 2,000 | 3.679120 | 3.649504 | 29.616 |
| **合并** | **6,000** | **3.660770** | **3.628044** | **32.726** |

6 份 `detections.csv` 逐字节完全一致（SHA-256 `391ec12b493b...`）。汇总 JSON 与逐轮 CSV 见 [data/](data/)。
