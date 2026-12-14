from pathlib import Path
d=Path("docs/inference-deep-dive")
exp=d/"experiments/yolo26m-engine-operators"
def insert(p, s):
 text=p.read_text()
 t,more=text.split('\n\n',1)
 assert s not in text
 p.write_text(t+'\n\n'+s+'\n\n'+more)
insert(exp/'README.md','**最新实测**　[卷积与跨分支融合](projections.md)把相同输入下的纯推理 P50 从 2.90210 降到 **2.66748 ms**，P99 为 2.69727 ms。149 个输入的完整原始结果与初始 Engine 逐位一致。文中有两个批次的配对结果、硬件指标和复现命令。')
insert(exp/'nsight-compute.md','后续[卷积与跨分支融合](projections.md)对本页的 K2、K13、K25、上采样复制和两个分支块做了改写，实测 P50 为 2.66748 ms。下文保留当时的结果和下一步估算。')
insert(Path('tools/engine_plugins/README.md'),'''## 卷积与跨分支融合

在根目录运行 `sh tools/engine_plugins/build_projections.sh artifacts/yolo26m-roofline/narrow.onnx artifacts/yolo26m-roofline/narrow-base.cache artifacts/reproduce-projections`。构建脚本生成配套的 `optimized.engine` 和 `libprojections.so`。加载前请确认进程中没有注册旧版同名插件。适用本机静态 640、Batch 1、RTX 3060，默认应用路径不变。

[实验报告与验证方法](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/projections.md) · [图改写](fuse_projections.py) · [CUDA 源码](projections/) · [单层搜索](check_projections.py) · [中间特征验证](check_projection_graph.py)''')
insert(Path('tools/engine_profile/README.md'),'[卷积与跨分支融合实验](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/projections.md)用 [projection_counters.py](projection_counters.py) 分别对齐 167 和 159 次启动的引擎，检查 NCU、CUPTI 与测试清单的一致性。报告末尾附离线复核命令。')
p=d/'README.md'
s=p.read_text()
assert s.count('- [Nsight Compute 实测与窄卷积优化]')==1
s=s.replace('- [Nsight Compute 实测与窄卷积优化]', '- [卷积与跨分支融合](experiments/yolo26m-engine-operators/projections.md)，最新纯推理 P50 为 **2.66748 ms**，含两轮配对实验和 10 段子图的逐位校验。\n- [Nsight Compute 实测与窄卷积优化]')
s=s.replace('[硬件计数器实测](experiments/', '[跨分支融合](experiments/yolo26m-engine-operators/projections.md)把上采样和跳连合入后续卷积，消除了两处重复的矩阵运算。与上一版同批对照，纯推理 P50 从 2.90210 降到 2.66748 ms，P99 从 2.93274 降到 2.69727 ms。\n\n[硬件计数器实测](experiments/')
p.write_text(s)
