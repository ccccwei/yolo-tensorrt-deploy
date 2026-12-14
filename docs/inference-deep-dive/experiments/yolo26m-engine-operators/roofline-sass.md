# 从 sm_86 机器指令看 fast.engine 的四类插件

[后续硬件采样与实验](nsight-compute.md)验证了 SPPF 128 位访存，并记录了深度卷积扩大分块的实测取舍。下文保留改写前的静态诊断。

**最值得先试的是减少深度卷积的重复读取，以及改善 SPPF 的跨线程访存。** 前者六次调用合计约 68.20 µs，后者虽然在 CUDA 源码里用 8 字节结构体，编译后却拆成了两次 4 字节全局访问，且一个 warp 中相邻线程访问的地址相距很远。这些是可以验证的优化方向，不能据此断言有多少时间在等显存。

范围限定为 [第三轮](sub3.md) 的 RTX 3060、640×640、batch 1、FP16。这里只反汇编选定的 `libyolo.so`。本轮加入 RGB Stem、DW + SiLU、SPPF 三类插件，并沿用 [QKV Pack](qkv-pack.md)。TensorRT 内置卷积、注意力矩阵乘、重排和其他内核不在该库内。

## 先核对机器代码和实际调用

[Engine Inspector](evidence/sub3/fast.layers.json.gz) 有 10 个插件层。[已有 CUPTI 记录](evidence/sub3/fast-trace.json.gz) 中四次重放共计 40 次插件调用，函数名与库内 8 个设备函数一一对应。下表时间是同名函数在四次重放里的 GPU 总时长除以 4。一个函数若每帧执行两次，表中已经相加。这里没有重新运行 GPU。

| 设备函数 | 每帧次数 | 每次 grid × block | 寄存器/线程 | 静态共享内存 B/块 | 静态指令槽 | 每帧合计 µs |
|---|---:|---|---:|---:|---:|---:|
| rgbStem | 1 | 1600 × 128 | 44 | 9216 | 408 | 58.14725 |
| depthwise〈256,80〉 | 2 | 1600 × 128 | 40 | 0 | 304 | 44.44300 |
| depthwise〈512,40〉 | 1 | 800 × 128 | 40 | 0 | 304 | 10.97650 |
| depthwise〈256,40〉 | 1 | 400 × 128 | 40 | 0 | 304 | 6.08875 |
| depthwise〈512,20〉 | 1 | 200 × 128 | 40 | 0 | 304 | 3.84000 |
| depthwise〈256,20〉 | 1 | 100 × 128 | 40 | 0 | 304 | 2.85625 |
| sppf | 1 | 64 × 400 | 18 | 9216 | 144 | 21.80150 |
| pack | 2 | (16,13) × (32,8) | 28 | 2176 | 352 | 6.09675 |

插件合计 **154.25 µs**，占该次跟踪中全部 167 次内核调用的时长之和（均值 3112.43 µs）的 **4.96%**。这是对已部署引擎的归类。它没有衡量融合前已消掉的内核，也不代表还能省 154.25 µs。各内核时长相加可能重复计算重叠区间。不要用这个和去减关闭跟踪后的整图 P50。

[资源输出](evidence/roofline/sass/resources.txt) 中八个函数均为 `STACK:0 LOCAL:0`，反汇编也没有 `LDL`、`STL`。当前二进制没有看到寄存器溢出到线程局部内存的证据。寄存器数和共享内存大小会限制并发驻留，还需结合分配粒度、块大小、实际活跃 warp 等判断。直接降低寄存器上限可能引入新的溢出。

## 每个函数里有哪些指令

下表来自 [完整指令计数](evidence/roofline/sass/opcodes.csv)。每个地址只记一次，包含带谓词的指令、不同分支和填充用的 NOP。五个 DW 特化的逐操作码计数相同。宽度单位是每个有效线程每条指令的位数。下表的 32 位读写分别对应 `LDG.E.CONSTANT` 和 `STG.E`，地址操作数中的 `.64` 表示地址宽度。

| 函数 | 全局读 | 全局写 | 共享内存读写 | 计算及同步指令摘录 |
|---|---|---|---|---|
| rgbStem | 26 × 32 位，24 × 64 位 | 4 × 128 位 | 4 × LDS.128，16 × STS | 24 × HMMA.16816.F16，16 × HADD2，32 × MUFU.TANH，32 × FFMA |
| depthwise | 26 × 32 位 | 4 × 32 位 | 无 | 80 × FFMA，8 × FADD，8 × MUFU.TANH，12 × F2FP.PACK_AB |
| sppf | 2 × 32 位 | 8 × 32 位 | 30 × LDS.64，9 × STS.64 | 48 × HMNMX2，6 × BAR.SYNC |
| pack | 15 × 16 位 | 15 × 16 位 | 5 × LDS.U16，15 × STS.U16 | 5 × HMUL2，1 × BAR.SYNC，27 × BRA |

静态指令槽数不能直接换算成时钟周期。比如 HMMA 是 warp 协同执行的矩阵乘加，FFMA 是各线程的单精度乘加。QKV 存在互斥路径，边界处有谓词屏蔽，无法用表中读写次数直接乘总线程数。

### 第 0 层 RGB Stem

[stem.cu](../../../../tools/engine_plugins/stem.cu) 让一个 warp 处理 16 个相邻输出位置、每个位置 64 个通道。每个 warp 有 3 组 K，每组 8 条 `HMMA.16816.F16`。按矩阵形状计算，首层卷积有两种不同口径。

- 模型有效 MAC 为 `320 × 320 × 64 × 27 = 176,947,200`，其中 27 是 3×3×RGB。
- 按实际矩阵指令覆盖的 MAC 槽位为 `1600 × 4 × 24 × 16 × 8 × 16 = 314,572,800`。K 方向打包为 48，27/48 即 56.25% 的槽位对应原始卷积系数，边缘空间补零另计。每个 MAC 按两次浮点运算折算时，两项都需乘 2。

K 补零占比不能直接解释成可节省时间。线程还要读取 FP32 图像、转换类型、加偏置、执行 SiLU，再用共享内存调整顺序。每线程 4 条 128 位全局写共写出 64 B，合计 13,107,200 B，恰好等于 FP16 输出大小。可以试验更紧凑的 K 排列，但原实现保留了基线卷积的累加顺序。重排可能改变 FP16 舍入，必须重新比较原始输出。

### 第 23 层 DW + SiLU

[dw_silu.cu](../../../../tools/engine_plugins/dw_silu.cu) 每线程算 2×2 个位置、每位置两个通道。连续线程读取相邻通道对，`half2` 合并了数据搬运。卷积依旧按 FP32 累加。80 条 FFMA 对应 8 个标量输出各 9 次卷积乘加及各 1 次激活乘加。偏置相加之后先舍入至 FP16，再转回 FP32 计算 SiLU。减少类型转换需留意这处舍入。

对于形状 `[1,C,S,S]`，每个 2×2 输出块加载一个 4×4 邻域。相邻块有重叠。一个维度有 S/2 个块，每块取 4 个位置，最外面两端各跳过 1 个越界位置，所以一维有效读位置数是 `2S−2`。结合 SASS 中 16 条带谓词的输入读、10 条系数读和 4 条结果写，可以估计所有有效线程请求的字节数。

| 六次调用合计 | 每次调用按张量算一次 B | 每次调用按有效线程访问求和 B | 六次张量字节数 B | 六次线程请求 B |
|---|---|---|---:|---:|
| 输入 | 2CS² | 2C(2S−2)² | 9,625,600 | 37,126,144 |
| 9 个系数及偏置 | 20C | 20C(S/2)² | 40,960 | 24,064,000 |
| 输出 | 2CS² | 2CS² | 9,625,600 | 9,625,600 |
| 总计 | | | 19,292,160 | 70,815,744 |

两者相差约 3.67 倍。这里统计了相同地址被多个线程重复请求的情形。权重只有数十 KB，缓存可能吸收大量请求，所以 **70,815,744 B 不能作为 DRAM 字节数代入 Roofline**。建议先在两次 80×80 调用上对比更大的空间分块，观察寄存器与溢出变化。两次合计占六次 DW 时间的约 65%。若重复读取原本就被缓存吸收，增加每线程工作量的收益可能很小。

### 第 9 层 SPPF

[sppf.cu](../../../../tools/engine_plugins/sppf.cu) 一个块处理四个通道和全部 400 个空间位置。三轮 5×5 最大池化拆成横向及纵向，使用两片 24×24×8 B 共享内存，各阶段在读取相邻线程写入的共享数据前进行块内同步。反汇编出现 6 条 `BAR.SYNC`，并有 48 条成对处理 FP16 的 `HMNMX2`。

源码中的结构体 `Four` 对齐为 8 B。实际 `sppf` 在偏移 `0x1a0` 和 `0x1b0` 分别读取 `[R4.64+0x4]` 和 `[R4.64]`。两条都是 32 位全局读。四份输出各拆成两条 32 位写。同一结构体在共享内存中则使用 64 位的 `LDS.64` 和 `STS.64`。

相邻线程的 `pixel` 相差 1，输入地址相差 `64 × 8 = 512 B`，输出地址相差 `256 × 8 = 2048 B`。这是全局访问难以在 warp 内合并的直接证据。可以分两步试验。先显式用 64 位读写，检查指令是否合并，再让相邻线程覆盖相邻通道组，比较转置代价与池化收益。即使编译器把两次访问合并，跨线程步长也不会随之改变。同步等待时长、缓存命中及实际传输量仍待测量。

### 第 10、22 层 QKV Pack

[qkv_pack.cu](../../../../tools/engine_plugins/qkv_pack.cu) 用 `half[32][34]` 做共享内存转置。输入和输出都是每线程 16 位读写，读时相邻线程取连续通道，转置后写时相邻线程覆盖连续位置。最后一块只有 16 个有效空间位置。仅 Q 乘缩放系数，V 需要多写一份空间布局。反汇编的 15 个读位置、15 个写位置和 27 个跳转分布在多条路径中。

每次有效输入 `512 × 400 × 2 = 409,600 B`，Q/K/V 与额外空间 V 输出共 `(512 + 256) × 400 × 2 = 614,400 B`，共 1,024,000 B。这里没有注意力的矩阵乘。两次打包合计仅 6.10 µs，适合排在 DW 和 SPPF 之后。若尝试向量化，需同时保证转置前后地址连续性以及尾块正确性。

## 离线复查

在仓库根目录使用 Bash、CUDA 11.8 的 `cuobjdump`（V11.8.86）、`c++filt` 和 Python 3。只读本地文件，无需加载引擎。应先核对 [第三轮归档](evidence/sub3/summary.json) 及以下 SHA-256。重新编译或使用不同架构后，寄存器、指令和地址都可能改变。

| 文件 | SHA-256 |
|---|---|
| fast.engine | `cf4b88afcf65f60978f388a5f252b989027dece9e2c8dde842b1b658f02376c2` |
| libyolo.so | `35f953a2a41cf1e7ffcc43092838f996fd8de2f73f64fac6c3487fa5e753bc60` |

```bash
set -eo pipefail
base=artifacts/yolo26m-sub3/selected
exp=docs/inference-deep-dive/experiments/yolo26m-engine-operators
out=$(mktemp -d)
cuobjdump --version
sha256sum "$base"/{fast.engine,libyolo.so}
cuobjdump -arch sm_86 -res-usage "$base/libyolo.so" | c++filt > "$out/resources.txt"
cuobjdump -arch sm_86 -sass "$base/libyolo.so" | c++filt > "$out/sm86.sass"
python3 - "$out" "$exp" <<'PY'
import collections, csv, gzip, json, pathlib, re, sys
out, exp = map(pathlib.Path, sys.argv[1:])
with gzip.open(exp / 'evidence/sub3/fast-trace.json.gz') as fp:
    trace = json.load(fp)
calls = {k['name']: k for k in trace['ranked_by_summed_device_time']
         if 'yolo_' in k['name']}
counts = {}
for line in (out / 'sm86.sass').read_text().splitlines():
    if 'Function :' in line:
        f = line.split('Function :', 1)[1].strip()
        assert f not in counts
        counts[f] = collections.Counter()
    if re.match(r'^\s*/\*[0-9a-f]+\*/', line):
        m = re.match(r'^\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z0-9_.]+)[\s;]', line)
        assert m, line
        counts[f][m[1]] += 1
assert counts.keys() == calls.keys() and len(counts) == 8
ops = sorted({op for hist in counts.values() for op in hist})
with (out / 'opcodes.csv').open('w', newline='') as fp:
    w = csv.writer(fp, lineterminator='\n')
    w.writerow(['kernel', 'calls_in_4', 'mean_sum_us_per_request', 'static_slots', *ops])
    for f, hist in sorted(counts.items()):
        k = calls[f]
        w.writerow([f, k['calls'], k['total_us_per_request'],
                    sum(hist.values()), *(hist[op] for op in ops)])
PY
diff -u "$exp/evidence/roofline/sass/resources.txt" "$out/resources.txt"
diff -u "$exp/evidence/roofline/sass/opcodes.csv" "$out/opcodes.csv"
echo "SASS 保存在 $out/sm86.sass"
```
