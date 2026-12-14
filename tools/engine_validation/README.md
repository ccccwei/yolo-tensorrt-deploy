# 验证 YOLO26m Engine 输出

`dump_outputs` 直接使用第 01 章的 OpenCV 前处理、TensorRT IO 检查、推理和 CPU 后处理。在同一个 context 中将每张图的相同 FP32 输入连续执行两次，两份输出逐位一致后，写出原始 `[1,300,6]` 和最终检测框 CSV。这里采集的数据仅用于正确性验证。

在项目根目录执行以下命令。最后一条命令中的 Engine 与插件路径需替换为本次实际构建的文件。

```bash
out=artifacts/inference-deep-dive/engine-validation
sh tools/engine_validation/build.sh "$out/dump_outputs"
.venv-export/bin/python tools/engine_validation/fixtures.py images "$out/fixtures"
.venv-export/bin/python tools/engine_validation/validate.py \
    --runner "$out/dump_outputs" --fixtures "$out/fixtures" \
    --control artifacts/yolo26m-2026-10-15/engines/control.engine \
    --candidate /path/to/candidate.engine --plugin /path/to/plugin.so \
    --output "$out/comparison"
```

构建脚本接受 `TensorRT_ROOT` 和 `CUDA_PATH`。对内置算子的候选 Engine 可省略 `--plugin`。可多次传 `--plugin` 或 `--control-plugin`，加载指定一侧 Engine 需要的插件。`--output` 使用新目录，每次调用保留其独立的 Engine 哈希、完整命令和二进制输出。

21 张固定输入由仓库中两张实拍图生成，涵盖原图、水平翻转、缩放、明暗变化、裁剪、平铺和 5 张合成图。合成图包含 0、114、255 的常量图、固定种子噪声及小尺寸棋盘。可将 `--fixtures` 指向更多真实图片所在目录，支持平铺目录中的 JPG、JPEG、PNG、BMP。

`report.json` 中 `bit_differences` 是按位置比较全部 6 列得到的 FP32 元素差异数。两次单 Engine 执行可重复、两个 Engine 的所有原始元素位模式一致、所有后处理检测行及顺序一致时，命令成功退出。数值相同但位模式不同（例如正负零）也会记录差异。报告中的类别差异与 0.25 分数阈值跨越数按输出行对齐计算。每张图另检查将全部候选行打乱顺序后是否仍为同一集合（含重复次数），便于识别并列分数导致的重排。坐标、分数和类别的逐列误差、首个差异的行列及位模式、实际框的分数/类别/整数坐标均可复核。若遇到非有限值、非法类别或同次 Engine 的两次结果不同，工具会报告输入名称并以错误退出。

固定输入通过可以证明本批样本相等。全数据集检测精度需要有标签验证集与 mAP 评估。真实图片路径同时接受原始 Engine 和候选 Engine，模型层面的对照固定了前处理。
