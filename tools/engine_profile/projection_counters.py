"""Join one CUDA Graph trace to NCU, using the benchmark input hashes.

Run separately for each variant. Indices are local to each graph. Trace times
come from repeated CUPTI requests, NCU time and bandwidth from kernel replay.
Supply uncompressed paths even when reading the gzip evidence archive.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

from capture_ncu import METRICS
from compare_narrow import load
from join_ncu import DURATION, READ, WRITE, number
from ncu_summary import COLUMNS, UNITS


LAUNCH = {
    **{f"grid_{d}": (f"launch__grid_dim_{d}", "") for d in "xyz"},
    **{f"block_{d}": (f"launch__block_dim_{d}", "block") for d in "xyz"},
    "registers_per_thread": ("launch__registers_per_thread", "register/thread"),
    "static_shared_bytes": ("launch__shared_mem_per_block_static", "byte/block"),
    "dynamic_shared_bytes": ("launch__shared_mem_per_block_dynamic", "byte/block"),
}
COUNTERS = {
    "tensor_instructions": ("sm__inst_executed_pipe_tensor.sum", "inst"),
    "global_load_sectors": ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "sector"),
    "l2_sectors": ("lts__t_sectors.sum", "sector"),
    "shared_load_conflicts": ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", ""),
    "shared_store_conflicts": ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", ""),
    **{f"block_limit_{k}": (f"launch__occupancy_limit_{k}", "block")
       for k in ("blocks", "registers", "shared_mem", "warps")},
}
RATES = {
    **{label: (key, UNITS[key]) for label, key in COLUMNS.items()},
    "sm_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "l1_throughput_pct": ("l1tex__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "theoretical_occupancy_pct": ("sm__maximum_warps_per_active_cycle_pct", "%"),
    "waves_per_sm": ("launch__waves_per_multiprocessor", ""),
}
EXPECTED_UNITS = {
    **UNITS, DURATION: "nsecond", READ: "byte", WRITE: "byte",
    **{key: unit for key, unit in {**LAUNCH, **COUNTERS, **RATES}.values()},
}


def table(path, delimiter=","):
    reader = csv.DictReader(io.StringIO(load(path).decode("utf-8-sig")), delimiter=delimiter, strict=True)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"{path}: missing or duplicate columns")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: malformed row")
    return rows


def capture(directory, manifest, variant, image):
    status = json.loads(load(directory / "status.json"))
    size = status["expected"]
    bench = json.loads(load(manifest))
    # Selected engines may have been renamed since profiling.
    hashes = status["sha256"]
    cmd = status["command"]
    for key, label, offset in (("engines", variant, -5), ("plugins", variant, -1), ("tensors", image, -4)):
        if hashes[Path(cmd[offset]).name] != bench[key][label]["sha256"]:
            raise ValueError(f"{directory}: {key} differ from benchmark")
    if (type(size) is not int or size < 1 or status["result"] != "success" or status["exit_code"]
            or status["captured"] != size or set(status["metrics"]) != set(METRICS)
            or any(cmd[cmd.index(k) + 1] != v for k, v in (
                ("--clock-control", "none"), ("--cache-control", "none"), ("--replay-mode", "kernel")))):
        raise ValueError(f"{directory}: unexpected capture parameters")
    raw = table(directory / "raw.csv")
    counts = table(directory / "counters.csv")
    if len(counts) != size or len(raw) != size + 1:
        raise ValueError(f"{directory}: incomplete NCU capture")
    units = raw.pop(0)
    for key, unit in EXPECTED_UNITS.items():
        if units[key] != unit:
            raise ValueError(f"{directory}: expected {key} in {unit!r}, found {units[key]!r}")
    for i, (r, c) in enumerate(zip(raw, counts), 1):
        if (int(r["ID"]) != int(raw[0]["ID"]) + i - 1 or int(c["kernel_index"]) != i
                or any(r[k] != c[k] for k in ("Kernel Name", *METRICS))):
            raise ValueError(f"{directory}: mismatched raw.csv and counters.csv at K{i}")
    return raw


def join(trace, raw, variant, image):
    copies = Path(str(trace) + ".copies.tsv")
    if (copies.exists() or Path(str(copies) + ".gz").exists()) and table(copies, "\t"):
        raise ValueError(f"{trace}: unexpected data transfers")
    launches = table(trace, "\t")
    size = len(raw)
    if not launches or len(launches) % size or len({(r["context"], r["stream"]) for r in launches}) != 1:
        raise ValueError(f"{trace}: incomplete or multi-stream trace")
    durations = [[] for _ in raw]
    previous = -1
    for n, t in enumerate(launches):
        request, pos = divmod(n, size)
        r = raw[pos]
        start, end = int(t["start_ns"]), int(t["end_ns"])
        if (int(t["request"]) != request + 1 or start <= previous or end <= start
                or t["kernel"] != r["Kernel Name"] or t["kernel"] in ("", "N/A")
                or any(int(t[key]) != number(r[metric], integer=True)
                       for key, (metric, _) in LAUNCH.items())):
            raise ValueError(f"{trace}: launch mismatch at request {request+1}, K{pos+1}")
        previous = start
        durations[pos].append(end - start)
    for i, (r, samples) in enumerate(zip(raw, durations), 1):
        ns = number(r[DURATION], positive=True)
        read, write = (number(r[key], integer=True) for key in (READ, WRITE))
        row = dict(variant=variant, image=image, kernel_index=i, kernel=r["Kernel Name"],
                   requests=len(samples), trace_us=median(samples)/1000, ncu_us=ns/1000,
                   sm_MHz=round(number(r["sm__cycles_elapsed.avg.per_second"])/1e6, 2),
                   dram_read_bytes=read, dram_write_bytes=write, dram_bytes=read+write,
                   ncu_dram_GB_s=round((read+write)/ns, 3))
        row.update({label: number(r[key], integer=True) for label, (key, _) in {**LAUNCH, **COUNTERS}.items()})
        row.update({label: number(r[key]) for label, (key, _) in RATES.items()})
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("ncu_directory", type=Path)
    p.add_argument("benchmark_inputs", type=Path, help="paired/inputs.json")
    p.add_argument("variant", help="engine and plugin label in the benchmark input manifest")
    p.add_argument("image", choices=("bus", "zidane"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        raw = capture(a.ncu_directory, a.benchmark_inputs, a.variant, a.image)
        result = list(join(a.trace, raw, a.variant, a.image))
        with a.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    except (ValueError, KeyError, OSError, csv.Error) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
