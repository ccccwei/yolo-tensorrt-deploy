from pathlib import Path
p=Path("docs/inference-deep-dive/experiments/yolo26m-engine-operators/projections.md")
s=p.read_text()
s=s.replace('<!-- result -->','''**纯推理 P50 从 2.90210 降至 2.66748 ms，减少 234.62 µs（8.08%）。** P99 从 2.93274 降至 2.69727 ms。最终版在 8,000 次配对测速和独立 10,000 次长测中均低于 2.8 ms。149 个输入的 268,200 个原始输出值与最初的 FP16 Engine 逐位一致。实测文件另存，应用默认 Engine 保持不变。

最值得复用的方法是沿着拼接找到下一个卷积。最近邻上采样会产生四份完全相同的低分辨率特征。把它们的共同部分只算一次，让四个高分辨率位置分别继续累加，能同时减少显存搬运和矩阵运算。这个局部路径的跟踪时间从 154.58 降到 75.03 µs。[关键推导](#32-最近邻上采样能少做多少乘法) · [配套文件与重建命令](#7-使用与复现)''')
s=s.replace('<!-- second -->','''| 版本 | kernel 数 | P50 ms | P95 ms | P99 ms | 最大 ms | 单流图/s |
|---|---:|---:|---:|---:|---:|---:|
| old，上一轮选用版 | 167 | 2.90210 | 2.92358 | 2.93274 | 2.96130 | 344.82 |
| neck，复测第一批最优版 | 163 | 2.71777 | 2.73926 | 2.75049 | 2.78528 | 367.96 |
| exit，再融合 model.16 出口 | 162 | 2.69116 | 2.71069 | 2.71777 | 2.73303 | 371.81 |
| **tail，出口和内部两路都融合** | **159** | **2.66748** | **2.68896** | **2.69727** | **2.74646** | **375.09** |

- 8 对测试中 tail 全部快于 old，各对中位数缩短 218.02–241.70 µs，差值中位数 237.06 µs。相对 neck，单改出口中位节省 26.74 µs，叠加内部两路又省 23.44 µs，这两步也都是 8/8 更快。最大单次值在 exit 更低，按中位数和 P99 选择 tail。
- 吞吐按 8,000 除以该版本 8 次正式测量的 host wall time 之和。第二批记录到 49–74°C。GPU 利用率至少 90% 的样本里，old 和 tail 的 SM 频率中位数分别为 1,860 和 1,845 MHz。两版没有锁频。
- **长测**　tail 单独预热 2 s，再用 bus 连续执行 10,000 次，P50 为 2.68750 ms，P95 为 2.69922 ms，P99 为 2.70117 ms，最大 2.71094 ms。与配对实验合计 18,000 次都低于 2.8 ms。测速只覆盖两个常驻输入和本机当时的负载，不能据此承诺线上每帧都在 2.8 ms 以内。

[逐轮结果](evidence/projections/confirm/runs.csv) · [完整逐次时间](evidence/projections/confirm/compute.csv.gz) · [每对差值](evidence/projections/confirm/stats.json) · [吞吐分母](evidence/projections/confirm/host-seconds.json) · [设备遥测](evidence/projections/confirm/results.json.gz) · [连续长测](evidence/projections/endurance-stats.json) · [长测原始时间](evidence/projections/endurance.json.gz)''')
s=s.replace('<!-- next -->','''按相同的原始模型 68.425728 GFLOP 除以 P50，等效吞吐由 23.58 提升到 **25.65 TFLOP/s**。这是跨版本的任务吞吐，不能当成硬件 Tensor Core 利用率。

若继续向 2.6 ms 探索，按本批 P50 还差 67.48 µs。新版最慢的两层 K11、K23 分别约 175.85、165.05 µs，对应旧 K14 和 K26，Tensor 活跃 78.72%、86.92%，长记分板只有 2.73%、0.82%。如果只优化它们，需要合计缩短约 20%，现有指标没有显示这么大的纯等待。更值得先测的两项是新版 K3、K4、K9 的中间特征读写，以及 K10、K22 减少每块工作量后增加的访存请求。这个 2.6 ms 仅作下一步的预算示例，本轮没有达到。''')
s=s.replace('<!-- counters -->\n\n','')
s=s.replace('<!-- rebuild -->','''本轮从上述脚本实际重建的 [Engine](evidence/projections/rebuild/optimized.build.json) 为 `077c08ed`、库为 `a163d575`，二进制哈希与测速文件不同。两版 ONNX 和导出的 [Inspector](evidence/projections/rebuild/optimized.layers.json.gz) 与[实测版](evidence/projections/engines/ptail.layers.json.gz)逐字节一致。重建版通过了[固定集](evidence/projections/validation/rebuild.json.gz)和 [COCO128](evidence/projections/validation/rebuild-coco.json.gz) 两轮校验。文中的速度使用第 7.1 节那对文件。''')
s=s.replace('下面每行都在上一行基础上增加改动，表里的参数写全，exit 和 tail 分别从 neck 出发。','表内均为完整参数，exit 和 tail 分别从 neck 出发。')
s=s.replace('用异或重排地址，避免相邻线程反复访问同一存储体','用异或重排地址，减少相邻线程访问同一存储体时的冲突')
p.write_text(s)
