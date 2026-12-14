"""Generate the static, measured Roofline and kernel comparison figure for the report."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


def draw(evidence, dest):
    calib = json.loads((evidence / "roofline/summary.json").read_text())["calibration"]
    peak = calib["gemm_fp16_acc16"]["median"]
    bw = calib["copy_uint4"]["median"] / 1000
    with (evidence / "ncu/baseline/hotspots.csv").open() as f:
        layers = {int(r["kernel_index"]): r for r in csv.DictReader(f) if r["case"] == "bus" and int(r["flops"])}
    with (evidence / "ncu/experiment/comparison.csv").open() as f:
        data = list(csv.DictReader(f))
    ink, old, new, grid = "#152f48", "#4273ac", "#008576", "#dce4ea"
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink})
    fig, (a, b) = plt.subplots(ncols=2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.073, right=.967, bottom=.18, top=.74, wspace=.25)
    fig.text(.046, .915, "YOLO26m   /   RTX 3060     ·     实测 Roofline 与局部耗时", weight="bold", fontsize=17)
    fig.text(.046, .851, "左图采用NCU 多轮重放的实际 DRAM 计数和对应时间。右图独立采集 CUDA Graph 的 kernel 执行时间。", fontsize=11)
    a.set_title("01    重点卷积   ·   bus 输入", loc="left", pad=13, weight="bold")
    b.set_title("02    改写的五个 kernel   ·   两图共 128 帧均值", loc="left", pad=13, weight="bold")
    for ax in (a,b):
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6)
    a.set(xscale="log", yscale="log", xlim=(15,780), ylim=(4,64))
    a.set_xticks([16,32,64,128,256,512])
    a.set_yticks([4,8,16,32,64])
    for axis in (a.xaxis,a.yaxis):
        axis.set_major_formatter(ScalarFormatter())
    a.minorticks_off()
    a.grid(color=grid)
    a.plot([15,peak/bw,780],[15*bw,peak,peak],color=ink,lw=1.6)
    a.text(460,49,f"{peak:.2f} TFLOP/s",ha="center",fontsize=9)
    a.text(17,11,f"{bw*1000:.1f} GB/s",fontsize=9)
    a.set_xlabel("每实际读写 1 字节的算法计算量  (FLOP/B)",labelpad=9)
    a.set_ylabel("等效算力  (TFLOP/s)",labelpad=9)
    for k,layer in layers.items():
        x,y=float(layer["dram_flop_per_byte"]),int(layer["flops"])/float(layer["ncu_us"])/1e6
        a.scatter(x,y,s=46,color=old,zorder=3)
        if k in (8,9):
            continue
        pos={1:(19,-4),2:(-8,12),6:(30,-18),7:(-28,-20),13:(-43,-8),14:(-5,-24),25:(31,-15),26:(3,-26)}[k]
        a.annotate({6:"K6 / 8",7:"K7 / 9"}.get(k,f"K{k}"),(x,y),xytext=pos,textcoords="offset points",
                   ha="center",arrowprops=dict(arrowstyle="-",color=ink,lw=.7),fontsize=9)
    for row in data:
        k=int(row["kernel"])
        if row["variant"] != "combo" or row["image"] != "bus" or k==52:
            continue
        f=int(layers[k]["flops"])
        x,y=f/(int(row["read_B"])+int(row["write_B"])),f/float(row["ncu_us"])/1e6
        a.scatter(x,y,marker="D",s=40,color=new,zorder=4)
    a.text(35,5.7,"◆   新版 K6–K9",color=new,fontsize=10)
    a.text(35,4.6,"●   基线卷积",color=old,fontsize=10)
    b.grid(axis="x",color=grid)
    ticks=(6,7,8,9,52)
    for i,k in enumerate(ticks):
        for j,(variant,color) in enumerate([("fast",old),("combo",new)]):
            val=mean(float(r["graph_mean_us"]) for r in data if r["variant"]==variant and int(r["kernel"])==k)
            y=i+j*.33
            b.barh(y,val,.27,color=color,label=(["基线","合并版"][j] if i==0 else None))
            b.text(val+.6,y,f"{val:.2f}",va="center",fontsize=9)
    b.set_yticks([k+.165 for k in range(5)],labels=[f"K{k}" for k in ticks])
    b.set_xlim(0,40)
    b.set_ylim(4.8,-.45)
    b.set_xlabel("平均执行时间  (µs)",labelpad=9)
    b.legend(frameon=False, loc="lower right",handlelength=1)
    fig.savefig(dest,dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("dest",type=Path)
    draw(**vars(parser.parse_args()))
