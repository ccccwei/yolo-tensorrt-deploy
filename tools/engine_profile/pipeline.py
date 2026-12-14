"""Offline audit of the YOLO26m split-projection experiments.

Recompute the latency budget from matched runs, align CUPTI launches and
report static instruction counts from the actual plugin binaries.
"""

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from statistics import median

from check_timings import stats, verify_batch
from compare_narrow import load
from multiscale import rank_kernels, trace, write_csv

# 1-based CUPTI positions. Keep repeated convolution names separate.
GROUPS = [
    ("model.2 inner + exit", (8, 9), (8,)),
    ("model.4 entry", (11,), (10,)),
    ("model.4 exit", (18,), (17,)),
    ("model.6 3x3", (22, 23, 24, 25), (21, 22, 23, 24)),
    ("model.10 slice", (46, 47), (45,)),
    ("model.10 pe", (53, 54), (51,)),
    ("model.10 join", (58, 59), (55,)),
    ("model.11 upsample", (61,), (57,)),
    ("model.13 3x3", (63, 64, 65, 66), (59, 60, 61, 62)),
    ("model.14 upsample", (69,), (65,)),
    ("model.16 exit", (76,), (72,)),
    ("model.19 3x3", (80, 81, 82, 83), (76, 77, 78, 79)),
    ("model.22 slice", (89, 90), (85,)),
    ("model.22 pe", (99, 100), (94,)),
    ("model.22 join", (104, 105), (98,)),
    ("model.23 classification 1", (128,), (121,)),
    ("model.23 classification 2", (130,), (123,)),
]


JOINS = {26: "model.6 exit", 64: "model.13 exit", 74: "model.19 entry", 81: "model.19 exit"}


def timing_budget(path, batch_name, labels, long_name=None):
    batch = path / batch_name
    verify_batch(batch)
    wall = json.loads((batch / "host-seconds.json").read_text())
    samples = {k: [] for k in labels}
    with gzip.open(batch / "compute.csv.gz", "rt") as src:
        for r in csv.DictReader(src):
            samples[r["engine"]].append(float(r["compute_ms"]))
    if long_name:
        long = json.loads(load(path / f"{long_name}.json"))
        if len(long) != 10000 or any(t["h2dMs"] or t["d2hMs"] for t in long):
            raise ValueError("Unexpected long-run data")
        samples[long_name] = [r["computeMs"] for r in long]
    results = {}
    for label, times in samples.items():
        if label != long_name and len(times) != 8000:
            raise ValueError(f"Incomplete measurements for {label}")
        metrics = stats(times)
        metrics["ge_2_4"] = sum(t >= 2.4 for t in times)
        if label != long_name:
            seconds = sum(v for k, v in wall.items() if k.endswith("-" + label))
            metrics["images_per_s"] = round(len(times) / seconds, 2)
        else:
            metrics["first_1000_ms"] = median(times[:1000])
            metrics["last_1000_ms"] = median(times[-1000:])
        results[label] = metrics
    return results


def verify_inputs(root):
    """Tie repeated measurements to identical plans, libraries and input tensors."""
    seen = {}
    for batch in ("paired", "confirm", "direct"):
        manifest = json.loads((root / batch / "inputs.json").read_text())
        for kind, entries in manifest.items():
            for label, meta in entries.items():
                key = (kind, label)
                if seen.setdefault(key, meta["sha256"]) != meta["sha256"]:
                    raise ValueError(f"{batch}: different hash for {key}")
    if seen["engines", "final"] != seen["engines", "joins"]:
        raise ValueError("Expected a plugin-only comparison")
    selected = {}
    for line in (root / "selected.sha256").read_text().splitlines():
        digest, filename = line.split()
        selected[filename] = digest
    for kind, filename in (("engines", "optimized.engine"), ("plugins", "libpipeline.so")):
        if selected[filename] != seen[kind, "joins"]:
            raise ValueError(f"Selected {filename} differs from the timed version")
    for subset, count in (("fixed", 21), ("coco", 128)):
        report = json.loads(load(root / "validation" / f"joins-{subset}.json"))
        candidate = report["engines"]["candidate"]
        if (
            candidate["engine_sha256"] != seen["engines", "joins"]
            or candidate["plugins_sha256"] != [seen["plugins", "joins"]]
            or report["shape"] != [1, 300, 6]
            or len(report["images"]) != count
            or report["totals"]["detections_identical_images"] != count
            or any(r["control_raw_sha256"] != r["candidate_raw_sha256"] for r in report["images"])
        ):
            raise ValueError(f"{subset}: validation mismatch")


def verify_tail(root, count):
    """Match the unfiltered timeline of the outlier run against the per-frame archive."""
    batch = root / "direct"
    timeline = json.loads(load(batch / "3-zidane-joins.json"))
    with gzip.open(batch / "compute.csv.gz", "rt") as src:
        values = [
            float(r["compute_ms"])
            for r in csv.DictReader(src)
            if (r["round"], r["image"], r["engine"]) == ("3", "zidane", "joins")
        ]
    if values != [r["computeMs"] for r in timeline] or any(r["h2dMs"] or r["d2hMs"] for r in timeline):
        raise ValueError("Unexpected transfers or inconsistent GPU times in outlier run")
    indices = [i for i, v in enumerate(values, 1) if v >= 2.4]
    if len(indices) != count:
        raise ValueError("Outlier run does not account for every slow frame")
    print("direct 3-zidane-joins >=2.4 ms", indices)


def check_routing(sig):
    old = sig["base"]
    changed = [i for i in range(1, 144) if sig["tiles"][i] != old[i]]
    if changed != [9, 18]:
        raise ValueError(f"Unexpected tile changes: {changed}")
    # The fused exit consumes old K8 and K9. All other launches here must
    # match the tile control, including the second newly tiled projection.
    if (
        sig["exits"][1:8] != old[1:8]
        or sig["exits"][9:] != sig["tiles"][10:]
        or sig["exits"][8] != sig["final"][8]
    ):
        raise ValueError("Unexpected change beyond the exit pair")
    a = {i for _, group, _ in GROUPS for i in group}
    b = {i for _, _, group in GROUPS for i in group}
    if [r for i, r in enumerate(old) if i not in a] != [r for i, r in enumerate(sig["final"]) if i not in b]:
        raise ValueError("Recheck mapping outside the optimized regions")
    if [i for i in range(1, 137) if sig["final"][i] != sig["joins"][i]] != list(JOINS):
        raise ValueError("Unexpected changes beyond the four 40x40 projections")


def disassembly(path, sig):
    for label, positions in (
        ("previous", (8, 9, 18)),
        ("tiles", (8, 9, 18)),
        ("final", (8, 10, 17, 21, 22, 57, 65, 72, 121, 123, *JOINS)),
        ("joins", tuple(JOINS)),
    ):
        sections = re.split(r"Function : (\S+)\n", load(path / (label + ".sass")).decode())
        asm = dict(zip(sections[1::2], sections[2::2]))
        for i in positions:
            symbol = sig["base" if label == "previous" else label][i]
            code = asm[symbol[0]]
            yield {
                "version": label,
                "index": i,
                "grid_x": symbol[1],
                "grid_y": symbol[2],
                "threads": symbol[4],
                "registers": symbol[7],
                "shared_bytes": int(symbol[8]) + int(symbol[9]),
                "static_hmma": code.count("HMMA."),
                "static_ldl": code.count("LDL"),
                "static_stl": code.count("STL"),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.evidence
    verify_inputs(root)
    groups, sig, timings = [], {}, {}
    joins = []
    for image in ("bus", "zidane"):
        medians = {}
        for label, n in (("base", 143), ("tiles", 143), ("exits", 142), ("final", 136), ("joins", 136)):
            sequence, medians[label] = trace(root / f"{label}-{image}.tsv", n)
            if sig.setdefault(label, sequence) != sequence:
                raise ValueError(f"Different launches between inputs for {label}")
        check_routing(sig)
        timings[image] = medians["joins"]
        for k, name in JOINS.items():
            joins.append(
                {
                    "image": image,
                    "group": name,
                    "k": k,
                    "final_us": medians["final"][k],
                    "joins_us": medians["joins"][k],
                }
            )
        for label, before, after in GROUPS:
            mid = (8,) if before == (8, 9) else tuple(i - int(i > 9) for i in before)
            positions = {"base": before, "tiles": before, "exits": mid, "final": after}
            row = {"image": image, "group": label}
            for variant, idx in positions.items():
                row[variant + "_k"] = " ".join(map(str, idx))
                row[variant + "_us"] = round(sum(medians[variant][k] for k in idx), 4)
            groups.append(row)
    budget = timing_budget(root, "paired", ("previous", "tiles", "exits", "final"), "long")
    confirm = timing_budget(root, "confirm", ("final", "joins"), "endurance")
    direct = timing_budget(root, "direct", ("previous", "joins"))
    verify_tail(root, direct["joins"]["ge_2_4"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "budget.json").write_text(json.dumps(budget, indent=2) + "\n")
    (args.output / "confirm.json").write_text(json.dumps(confirm, indent=2) + "\n")
    (args.output / "direct.json").write_text(json.dumps(direct, indent=2) + "\n")
    write_csv(args.output / "regions.csv", groups)
    write_csv(args.output / "join-regions.csv", joins)
    write_csv(args.output / "ranking.csv", list(rank_kernels(timings, sig["joins"])))
    write_csv(args.output / "instructions.csv", list(disassembly(root, sig)))


if __name__ == "__main__":
    main()
