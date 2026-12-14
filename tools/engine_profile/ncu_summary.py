"""Verify and summarize the three 167-launch NCU runs of the selected YOLO26m engine.

Supply either the original capture root or its archived copy, the earlier
roofline evidence directory, and an empty destination. Standard library only.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from join_ncu import join, number, read_rows


CASES = {"bus": ("bus", "none"), "zidane": ("zidane", "none"), "cold": ("bus", "all")}
TARGETS = (2, 6, 7, 8, 9, 13, 25)
HOTSPOTS = sorted((*TARGETS, 1, 14, 26, 52, 85))
COLUMNS = {
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l2_throughput_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    **{f"{name}_pct": f"smsp__warp_issue_stalled_{name}_per_warp_active.pct"
       for name in ("long_scoreboard", "short_scoreboard", "math_pipe_throttle",
                    "wait", "barrier", "mio_throttle", "lg_throttle", "not_selected")},
}
UNITS = {
    "sm__cycles_elapsed.avg.per_second": "cycle/second",
    "lts__t_sectors.sum": "sector",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "sector",
    **{metric: "%" if label.endswith("_pct") else "warp" for label, metric in COLUMNS.items()},
}


def totals(layers):
    fields = ("kernel_count", "flops", "logical_bytes", "ncu_profiled_ns",
              "dram_read_bytes", "dram_write_bytes", "dram_bytes")
    sums = {k: sum(row[k] if isinstance(row[k], float) else int(row[k]) for row in layers)
            for k in fields}
    sums["layers"] = len(layers)
    sums["layers_zero_dram_writes"] = sum(row["dram_write_bytes"] == 0 for row in layers)
    return sums


def analyze(case, src, maps, work):
    image, cache = CASES[case]
    status = json.loads((src / "status.json").read_text())
    meta = json.loads((maps / "benchmarks.json").read_text())
    hashes = {Path(k).name: v for k, v in meta["device"]["sha256"].items()}
    hashes[image + ".bin"] = meta["benchmarks"]["paired"]["inputs"]["tensors"][image]["sha256"]
    expected = {k: hashes[k] for k in ("fast.engine", "libyolo.so", "kernel_trace", image + ".bin")}
    cmd = status["command"]
    if (status["sha256"] != expected or status["result"] != "success" or status["exit_code"]
            or status["captured"] != 167 or status["expected"] != 167
            or cmd[cmd.index("--cache-control") + 1] != cache
            or cmd[cmd.index("--clock-control") + 1] != "none"
            or cmd[cmd.index("--replay-mode") + 1] != "kernel"):
        raise ValueError(f"{src}: unexpected capture or workload")

    for name in ("raw.csv", "counters.csv", "measured.csv"):
        path = src / name
        data = path.read_bytes() if path.exists() else gzip.decompress((src / (name + ".gz")).read_bytes())
        (work / name).write_bytes(data)
    layers = join(work / "counters.csv", maps / "kernels.csv", maps / "layers.csv")
    saved = read_rows(work / "measured.csv", layers[0])
    if saved != [{k: str(v) for k, v in row.items()} for row in layers]:
        raise ValueError(f"{case}: measured.csv does not match recomputed layer counters")
    if UNITS.keys() - set(status["metrics"]):
        raise ValueError(f"{case}: required counters missing from capture manifest")
    raw = read_rows(work / "raw.csv", status["metrics"], raw=True)
    units = raw.pop(0)
    counts = read_rows(work / "counters.csv", status["metrics"])
    if len(counts) != 167 or len(layers) != 154:
        raise ValueError(f"{case}: unexpected layer or kernel count")
    for i, (original, row) in enumerate(zip(raw, counts), 1):
        if any(original[m] != row[m] for m in status["metrics"]):
            raise ValueError(f"{case}: raw metric mismatch at K{i}")
    for metric, unit in UNITS.items():
        if units[metric] != unit:
            raise ValueError(f"{case}: unexpected unit for {metric}")

    # Only a single-launch layer can be assigned an intensity for that launch.
    single = {row["first_kernel"]: row for row in layers if row["kernel_count"] == 1}
    rows = []
    for k in HOTSPOTS:
        count, layer = counts[k - 1], single[k]
        item = dict(case=case, kernel_index=k, layer_id=layer["layer_id"],
                    trace_us=layer["trace_us"], ncu_us=layer["ncu_profiled_ns"] / 1000,
                    sm_MHz=round(number(count["sm__cycles_elapsed.avg.per_second"]) / 1e6, 2))
        for field in ("flops", "logical_bytes", "dram_read_bytes", "dram_write_bytes", "dram_bytes",
                      "dram_flop_per_byte", "ncu_dram_GB_s"):
            value = layer[field]
            item[field] = round(value, 3) if isinstance(value, float) else value
        item["l2_sectors"] = number(count["lts__t_sectors.sum"], integer=True)
        item["global_load_sectors"] = number(count["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"],
                                             integer=True)
        item.update({label: number(count[metric]) for label, metric in COLUMNS.items()})
        rows.append(item)
    summary = dict(input=image, cache_control=cache, all_layers=totals(layers),
                   seven_convs=totals([single[k] for k in TARGETS]),
                   narrow_convs=totals([single[k] for k in range(6, 10)]))
    return summary, rows


def archive(src, dest):
    status = json.loads((src / "status.json").read_text())
    if hashlib.sha256((src / "capture.ncu-rep").read_bytes()).hexdigest() != status["report_sha256"]:
        raise ValueError(f"{src}: changed NCU report")
    dest.mkdir()
    prefix = str(Path.cwd()) + "/"
    for name in ("raw.csv", "counters.csv", "measured.csv", "capture.log", "status.json"):
        data = (src / name).read_bytes().replace(prefix.encode(), b"")
        if b"/home/" in data:
            raise ValueError(f"{src}: run the archive command from the project root")
        if name == "status.json":
            (dest / name).write_bytes(data)
        else:
            (dest / (name + ".gz")).write_bytes(gzip.compress(data, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "roofline", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--archive", action="store_true", help="Also archive live capture exports")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if any(args.destination.iterdir()):
        parser.error("Use an empty destination")
    rows, summary = [], {}
    for case in CASES:
        src = args.source / ("ncu-" + case)
        with tempfile.TemporaryDirectory(dir=args.destination) as work:
            summary[case], selected = analyze(case, src, args.roofline, Path(work))
        rows.extend(selected)
        if args.archive:
            archive(src, args.destination / src.name)
    with (args.destination / "hotspots.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
