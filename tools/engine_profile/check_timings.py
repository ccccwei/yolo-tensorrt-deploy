"""Recompute the matched YOLO timings and latency budgets from the multiscale archive."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def stats(times):
    values = sorted(times)
    if not values or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("Missing or invalid GPU times")
    n = len(values)
    return {
        "n": n,
        "p50_ms": median(values),
        "p95_ms": values[round(0.95 * (n - 1))],
        "p99_ms": values[round(0.99 * (n - 1))],
        "max_ms": values[-1],
        "mean_ms": round(mean(values), 6),
        "ge_2_6": sum(t >= 2.6 for t in values),
        "ge_3": sum(t >= 3 for t in values),
    }


def verify_batch(path):
    data = defaultdict(list)
    with gzip.open(path / "compute.csv.gz", "rt", newline="") as src:
        for r in csv.DictReader(src):
            key = (int(r["round"]), r["image"], r["engine"])
            times = data[key]
            if int(r["iteration"]) != len(times) + 1:
                raise ValueError(f"Out-of-order samples in {key}")
            times.append(float(r["compute_ms"]))

    record = json.loads((path / "stats.json").read_text())
    wall = json.loads((path / "host-seconds.json").read_text())
    pairs = [(i, image) for i in range(1, 5) for image in ("bus", "zidane")]
    labels = record["summary"]
    if record["pair_order"] != list(map(list, pairs)) or set(data) != {
        (*pair, label) for pair in pairs for label in labels
    }:
        raise ValueError(f"Unbalanced test in {path}")
    with (path / "runs.csv").open(newline="") as src:
        seen = set()
        for r in csv.DictReader(src):
            key = (int(r["round"]), r["image"], r["engine"])
            s = stats(data[key])
            if key in seen or any(float(r[k]) != s[k] for k in ("n", "p50_ms", "p95_ms", "p99_ms")):
                raise ValueError(f"Incorrect run statistics for {key}")
            seen.add(key)
        if seen != set(data):
            raise ValueError("Missing run statistics")

    for label, expected in labels.items():
        runs = [data[i, image, label] for i, image in pairs]
        s = stats(t for run in runs for t in run)
        if len(set(map(len, runs))) != 1 or s != expected:
            raise ValueError(f"Incorrect aggregate for {label}")
        seconds = sum(wall[f"{i}-{image}-{label}"] for i, image in pairs)
        print(path.name, label, s, f"{s['n'] / seconds:.2f} images/s")

    for comparison, expected in record["p50_savings_us"].items():
        left, right = comparison.split("-")
        diffs = [round((median(data[i, im, left]) - median(data[i, im, right])) * 1000, 3) for i, im in pairs]
        if diffs != expected:
            raise ValueError(f"Incorrect paired savings for {comparison}")
        print(comparison, f"median {median(diffs):.3f} us, {sum(v > 0 for v in diffs)}/8 faster")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    root = parser.parse_args().archive
    for batch in ("paired", "confirm"):
        verify_batch(root / batch)
    with gzip.open(root / "long.json.gz", "rt") as src:
        rows = json.load(src)
    s = stats(r["computeMs"] for r in rows)
    if any(r["h2dMs"] or r["d2hMs"] for r in rows) or s != json.loads((root / "long-stats.json").read_text()):
        raise ValueError("Unexpected transfers or inconsistent long-run statistics")
    print("long", s)
    with gzip.open(root / "warmups/results.json.gz", "rt") as src:
        warmups = json.load(src)
    grouped = defaultdict(list)
    for name, run in warmups["runs"].items():
        times = run["compute_ms"]
        over = [i for i, t in enumerate(times, 1) if t >= 2.6]
        if len(times) != 600 or over != run["over"] or stats(times) != run["stats"]:
            raise ValueError(f"Unexpected warm-up record for {name}")
        grouped[name.split("-")[1]].extend(times)
    if {k: stats(v) for k, v in grouped.items()} != warmups["summary"]:
        raise ValueError("Inconsistent warm-up summary")
    print("warmups", warmups["summary"])


if __name__ == "__main__":
    main()
