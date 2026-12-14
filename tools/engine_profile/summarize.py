"""Summarize a CUPTI activity trace from kernel_trace.cpp (Python stdlib)."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows:
        raise ValueError("Empty trace")
    names = sorted({row["kernel"] for row in rows})
    if shutil.which("c++filt"):
        demangled = subprocess.run(["c++filt", "-n"], input="\n".join(names) + "\n", text=True,
                                   capture_output=True, check=True).stdout.splitlines()
        labels = dict(zip(names, demangled))
    else:
        labels = {name: name for name in names}
    requests = defaultdict(list)
    for row in rows:
        name = row.pop("kernel")
        item = {key: int(value) for key, value in row.items()}
        item["kernel"] = labels[name]
        requests[item["request"]].append(item)
    count = len(requests)
    if sorted(requests) != list(range(1, count + 1)):
        raise ValueError(f"Expected consecutive nonempty requests in {path}")
    request_stats = []
    kernel_stats = defaultdict(list)
    gaps = []
    for request_id, runs in sorted(requests.items()):
        runs.sort(key=lambda k: k["start_ns"])
        first = runs[0]["start_ns"]
        end = first
        previous = None
        idle = 0
        duration_sum = 0
        for r in runs:
            start, stop = r["start_ns"], r["end_ns"]
            elapsed = stop - start
            if elapsed <= 0:
                raise ValueError("Invalid kernel duration")
            duration_sum += elapsed
            kernel_stats[r["kernel"]].append(elapsed)
            if start > end:
                idle += start - end
                gaps.append(dict(request=request_id, gap_us=(start - end) / 1000,
                                 after=previous, before=r["kernel"]))
            if stop > end:
                end, previous = stop, r["kernel"]
        span = end - first
        streams = sorted({(r["context"], r["stream"]) for r in runs})
        request_stats.append(dict(request=request_id, kernels=len(runs), span_us=span / 1000,
                                  active_union_us=(span - idle) / 1000, inter_kernel_gap_us=idle / 1000,
                                  sum_kernel_us=duration_sum / 1000, streams=streams))
    ranked = []
    for name, durations in sorted(kernel_stats.items(), key=lambda kv: -sum(kv[1])):
        ranked.append(dict(name=name, calls=len(durations), total_us_per_request=sum(durations) / (1000 * count),
                           median_single_call_us=statistics.median(durations) / 1000))
    # These are independently selected name substrings; tagged rows can overlap.
    tags = {}
    for tag, patterns in {"plugin_resize_concat": ("yolo_neck::resizeconcat",),
                          "resize": ("resize", "upsample"), "copy": ("copy",),
                          "format": ("reformat",), "hwc8": ("hwc8",), "cutlass": ("cutlass",)}.items():
        matches = [r for r in ranked if any(p in r["name"].lower() for p in patterns)]
        tags[tag] = dict(kernels=len(matches), mean_sum_us_per_request=sum(r["total_us_per_request"] for r in matches))
        tags[tag][f"calls_{count}_requests"] = sum(r["calls"] for r in matches)
    copy_path = Path(str(path) + ".copies.tsv")
    copy_stats = {}
    if copy_path.exists():
        with copy_path.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                kind = {"1": "H2D", "2": "D2H", "8": "D2D"}.get(row["copy_kind"], row["copy_kind"])
                stat = copy_stats.setdefault(kind, dict(calls=0, bytes=0, summed_us=0.0))
                stat["calls"] += 1
                stat["bytes"] += int(row["bytes"])
                stat["summed_us"] += (int(row["end_ns"]) - int(row["start_ns"])) / 1000
    # Keep the old four-request keys for archived experiments.
    copy_key = "cuda_memcpy_activity_four_requests" if count == 4 else "cuda_memcpy_activity"
    return {"requests": request_stats, copy_key: copy_stats, "ranked_by_summed_device_time": ranked,
            "kernel_name_substrings": tags,
            "largest_intervals_without_kernel_activity": sorted(gaps, key=lambda g: -g["gap_us"])[:12]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    result = summarize(args.trace)
    with args.summary.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["requests"], indent=2))
