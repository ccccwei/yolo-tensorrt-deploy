from pathlib import Path
d=Path('docs/inference-deep-dive')
x=d/'experiments/yolo26m-engine-operators'
p=d/'README.md'
s=p.read_text().replace('- [卷积与跨分支融合](experiments/yolo26m-engine-operators/projections.md)，最新纯推理 P50', '- [多尺度分支、卷积与注意力](experiments/yolo26m-engine-operators/multiscale.md)，最新纯推理 P50 为 **2.51099 ms**，P99 为 2.54163 ms，149 张图片的原始输出逐位一致。\n- [卷积与跨分支融合](experiments/yolo26m-engine-operators/projections.md)，该轮纯推理 P50')
s=s.replace('[跨分支融合](experiments/yolo26m-engine-operators/projections.md)把', '[多尺度融合](experiments/yolo26m-engine-operators/multiscale.md)进一步减少 16 次 GPU 调用，改写八个卷积和两处 Softmax。与上一轮同批比较，纯推理 P50 从 2.66553 降到 2.51099 ms，实测吞吐 398.14 图/秒。新版硬件计数器受限，逐核分析依据为 CUPTI 时间和插件反汇编。\n\n[跨分支融合](experiments/yolo26m-engine-operators/projections.md)把')
p.write_text(s)
p=x/'README.md'
s=p.read_text().replace('**最新实测**　[卷积与跨分支融合]', '**最新实测**　[多尺度分支、卷积与注意力](multiscale.md)进一步把纯推理 P50 从 2.66553 降到 **2.51099 ms**。8,000 次配对测试与 10,000 次长测均低于 2.6 ms，149 张原始输出逐位一致。\n\n[卷积与跨分支融合]')
p.write_text(s)
def insert(p,paragraph):
 head,body=p.read_text().split('\n\n',1)
 p.write_text(head+'\n\n'+paragraph+'\n\n'+body)
insert(x/'projections.md','后续[多尺度分支、卷积与注意力优化](multiscale.md)在本页版本上继续改写，达到 2.51099 ms 的纯推理 P50。下文保留本轮数据及其预算。')
insert(Path('tools/engine_plugins/README.md'), '''## 多尺度投影、卷积与 Softmax

运行 `sh tools/engine_plugins/build_multiscale.sh artifacts/yolo26m-roofline/narrow.onnx artifacts/yolo26m-projections/engines/ptail.cache artifacts/reproduce-multiscale`。最后可选 `branches`、`conv` 或 `fused`，默认构建完整融合版。每次使用新目录。反序列化 `optimized.engine` 前加载同目录的 `libmultiscale.so`，避免与其他版本重复注册。

[实测与验证](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/multiscale.md) · [改写入口](fuse_multiscale.py) · [三输出微图](check_front.py) · [3×3 微图](check_narrow.py) · [Softmax 微图](check_softmax.py)''')
insert(Path('tools/engine_profile/README.md'),'[多尺度融合的离线复核](../../docs/inference-deep-dive/experiments/yolo26m-engine-operators/multiscale.md)用 [multiscale.py](multiscale.py) 读取 159 和 143 次调用的两版轨迹、上一轮硬件计数和新版插件反汇编。新版 HMMA 计数为静态估算。')
