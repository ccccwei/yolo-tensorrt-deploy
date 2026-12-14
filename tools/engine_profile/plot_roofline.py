"""Render the logical roofline scatter plot from roofline.py's output folder."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


def plot(folder):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "layers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["flops"]) > 0]
    peak = summary["calibration"]["gemm_fp16_acc16"]["median"]
    bandwidth = summary["calibration"]["copy_uint4"]["median"] / 1000
    split = peak / bandwidth
    ink, grid = "#19324a", "#dce5ec"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink, "font.family": ["DejaVu Sans", "Noto Sans CJK JP"]})
    fig, ax = plt.subplots(figsize=(10.6, 5.9))
    fig.subplots_adjust(left=.10, right=.965, bottom=.16, top=.79)
    fig.text(.061, .915, "YOLO26m  /  RTX 3060     ·     Roofline 分析", fontsize=18, weight="bold")
    fig.text(.061, .852, f"按层边界逻辑字节估算   |   {len(rows)} 个含矩阵计算的执行层   |   每个点取 64 次 GPU 跟踪均值", fontsize=11)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlim(2, 1024)
    ax.set_ylim(.06, 100)
    ax.set_xticks([2**i for i in range(1, 11)])
    ax.set_yticks([.125, .5, 2, 8, 32, 64])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
    ax.grid(color=grid, linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("逻辑计算强度  (FLOP / byte)", labelpad=10, fontsize=12)
    ax.set_ylabel("等效算力  (TFLOP/s)", labelpad=10, fontsize=12)
    ax.plot([2, split, 1024], [2*bandwidth, peak, peak], lw=2, color=ink)
    ax.axvline(split, color="#698299", lw=1, ls="--")
    ax.text(150, .65, f"转折点 {split:.1f} FLOP/B", fontsize=10)
    ax.text(940, 56, f"GEMM  {peak:.2f} TFLOP/s", ha="right", fontsize=10)
    ax.text(3.1, 6.8, f"Copy  {bandwidth*1000:.1f} GB/s", fontsize=10)
    ax.plot([5, 6], [5.7, 6*bandwidth], color="#698299", linewidth=1)
    for label, family, color, marker in [
            ("3×3", ("Conv3x3",), "#127796", "o"), ("1×1", ("Conv1x1",), "#e38a2e", "s"),
            ("MatMul", ("CaskGemmMatrixMultiply",), "#8056a3", "^"),
            ("RGB / DW", ("YoloRgbStem", "YoloDwSilu"), "#1b9276", "D")]:
        subset = [r for r in rows if r["group"] in family]
        ax.scatter([float(r["flop_per_byte"]) for r in subset], [float(r["model_tflops"]) for r in subset],
                   s=46, marker=marker, label=label, color=color, edgecolors="white", linewidths=.6,
                   alpha=.85, zorder=3)
    for i, pos in {1:(10,25), 2:(-10,39), 13:(-56,30), 14:(-28,-44), 26:(19,-27), 151:(34,-18)}.items():
        r = next(row for row in rows if int(row["first_kernel"]) == i)
        ax.annotate(f"K{i}", (float(r["flop_per_byte"]),float(r["model_tflops"])),
                    xytext=pos, textcoords="offset points", fontsize=10, ha="center", weight="bold",
                    arrowprops=dict(arrowstyle="-",color=ink, lw=.85), zorder=4)
    ax.legend(loc="lower right", frameon=False, fontsize=10, ncol=2, handletextpad=.2, columnspacing=.8)
    fig.savefig(folder / "roofline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
