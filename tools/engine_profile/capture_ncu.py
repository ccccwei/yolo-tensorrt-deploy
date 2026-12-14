"""Capture a single warm YOLO enqueue. Never treat trtexec success as a counter measurement."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

METRICS = [
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg.per_second",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_tensor.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct", "lts__t_sectors.sum",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    *[f"smsp__warp_issue_stalled_{reason}_per_warp_active.pct" for reason in (
        "long_scoreboard", "short_scoreboard", "math_pipe_throttle", "barrier",
        "lg_throttle", "mio_throttle", "wait", "not_selected")],
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_raw(text, expected):
    # NCU raw CSV has one header and one unit line before the per-launch records.
    rows = list(csv.reader(io.StringIO(text)))
    start = next(i for i, row in enumerate(rows) if "Kernel Name" in row and "ID" in row)
    fields = rows[start]
    missing = set(METRICS) - set(fields)
    if missing:
        raise ValueError(f"Missing metrics: {sorted(missing)}")
    records = [dict(zip(fields, row)) for row in rows[start+1:]
               if len(row) == len(fields) and row[fields.index("ID")].strip().isdigit()]
    if len(records) != expected:
        raise ValueError(f"Expected {expected} kernels, got {len(records)}")
    for record in records:
        for key in ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum"]:
            value = float(record[key].replace(",", ""))
            if not (0 <= value < float("inf")) or (key.startswith("gpu") and not value):
                raise ValueError(f"Invalid {key}")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "engine", "input", "plugin", "directory"):
        p.add_argument(name, type=Path)
    p.add_argument("--ncu", default=shutil.which("ncu"))
    p.add_argument("--expected", type=int, default=167)
    p.add_argument("--cache-control", choices=["none", "all"], default="none",
                   help="Use all for a separate cold-cache sensitivity test")
    p.add_argument("--auth", choices=["sudo", "pkexec"], help="Only with administrator authorization")
    a = p.parse_args()
    if not a.ncu or a.expected < 1:
        p.error("Need ncu and a positive launch count")
    paths = [path.resolve(strict=True) for path in (a.runner, a.engine, a.input, a.plugin)]
    ncu = str(Path(a.ncu).absolute())
    out = a.directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    command = ([a.auth] if a.auth else []) + [
        ncu, "--profile-from-start", "off", "--clock-control", "none", "--cache-control", a.cache_control,
        "--replay-mode", "kernel", "--section", "LaunchStats", "--section", "Occupancy",
        "--section", "SpeedOfLight_HierarchicalTensorRooflineChart",
        "--metrics", ",".join(METRICS), "--export", str(out / "capture"),
        str(paths[0]), str(paths[1]), str(paths[2]), "-", "ncu", str(paths[3])]
    status = dict(command=command, sha256={path.name: digest(path) for path in paths},
                  expected=a.expected, result="started", metrics=METRICS)

    def save():
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    save()
    # sudo reads the password via its own controlling terminal. Never read stdin here.
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out / "capture.log").write_text(proc.stdout)
    status["exit_code"] = proc.returncode
    report = out / "capture.ncu-rep"
    if "ERR_NVGPUCTRPERM" in proc.stdout:
        status["result"] = "ERR_NVGPUCTRPERM"
    elif proc.returncode or "==ERROR==" in proc.stdout or not report.is_file() or not report.stat().st_size:
        status["result"] = "capture_failed"
    else:
        status["result"] = "incomplete_report"
        save()
        read = subprocess.run([ncu, "--import", str(report), "--page", "raw", "--csv",
                               "--print-units", "base", "--print-kernel-base", "mangled"],
                              text=True, capture_output=True)
        (out / "raw.csv").write_text(read.stdout)
        (out / "import.log").write_text(read.stderr)
        read.check_returncode()
        records = parse_raw(read.stdout, a.expected)
        with (out / "counters.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["kernel_index", "Kernel Name", *METRICS],
                                    extrasaction="ignore")
            writer.writeheader()
            for i, record in enumerate(records, start=1):
                writer.writerow({"kernel_index": i, **record})
        status.update(result="success", captured=len(records), report_sha256=digest(report))
    save()
    print(f"{status['result']}: {out / 'status.json'}")
    return 0 if status["result"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
