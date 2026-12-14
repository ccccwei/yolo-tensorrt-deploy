"""Check two TensorRT engines against identical images. Exit 1 for any FP32 bit mismatch."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


COLUMNS = ("x1", "y1", "x2", "y2", "score", "class_id")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_detections(directory, names):
    groups = {name: [] for name in names}
    with (directory / "detections.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            groups[row["image"]].append(row)
    return groups


def read_output(path):
    data = np.fromfile(path, dtype=np.float32).reshape(300, 6)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite output: {path}")
    if not np.all((data[:, 4] >= 0) & (data[:, 4] <= 1)):
        raise ValueError(f"Score out of bounds: {path}")
    classes = data[:, 5]
    if not np.all((classes >= 0) & (classes < 80) & (classes == np.trunc(classes))):
        raise ValueError(f"Invalid class IDs: {path}")
    return data


def compare(left, right, image_paths):
    directory_count = len(image_paths)
    names = [path.name for path in image_paths]
    left_boxes = load_detections(left, names)
    right_boxes = load_detections(right, names)
    cases = []
    for path in image_paths:
        name = path.name
        a = read_output(left / (name + ".bin"))
        b = read_output(right / (name + ".bin"))
        changed = a.view(np.uint32) != b.view(np.uint32)
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        first = None
        if changed.any():
            row, col = np.argwhere(changed)[0]
            first = dict(row=int(row), column=COLUMNS[col], control=float(a[row, col]),
                         candidate=float(b[row, col]), control_bits=f"{a.view(np.uint32)[row, col]:08x}",
                         candidate_bits=f"{b.view(np.uint32)[row, col]:08x}")
        cases.append(dict(
            image=name, image_sha256=sha256(path), control_raw_sha256=sha256(left / (name + ".bin")),
            candidate_raw_sha256=sha256(right / (name + ".bin")), bit_differences=int(changed.sum()),
            differing_rows=int(changed.any(axis=1).sum()), first_difference=first,
            equal_row_multiset=Counter(row.tobytes() for row in a) == Counter(row.tobytes() for row in b),
            max_abs_by_column=dict(zip(COLUMNS, diff.max(axis=0).tolist())),
            mean_abs_by_column=dict(zip(COLUMNS, diff.mean(axis=0).tolist())),
            class_id_differences=int((a[:, 5] != b[:, 5]).sum()),
            score_threshold_crossings=int(((a[:, 4] >= .25) != (b[:, 4] >= .25)).sum()),
            min_distance_to_threshold=float(np.abs(a[:, 4] - .25).min()),
            detection_counts=[len(left_boxes[name]), len(right_boxes[name])],
            detections_identical=left_boxes[name] == right_boxes[name],
        ))
    totals = dict(
        images=directory_count, checked_raw_fp32=directory_count * 1800,
        raw_identical_images=sum(x["bit_differences"] == 0 for x in cases),
        bit_differences=sum(x["bit_differences"] for x in cases),
        first_difference=next((dict(image=x["image"], **x["first_difference"])
                               for x in cases if x["first_difference"]), None),
        row_multiset_identical_images=sum(x["equal_row_multiset"] for x in cases),
        max_abs_by_column={k: max(x["max_abs_by_column"][k] for x in cases) for k in COLUMNS},
        class_id_differences=sum(x["class_id_differences"] for x in cases),
        score_threshold_crossings=sum(x["score_threshold_crossings"] for x in cases),
        detections_identical_images=sum(x["detections_identical"] for x in cases),
        detection_counts=[sum(x["detection_counts"][i] for x in cases) for i in range(2)],
    )
    return {"totals": totals, "images": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Compiled dump_outputs")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--control-plugin", type=Path, action="append", default=[])
    parser.add_argument("--plugin", type=Path, action="append", default=[], help="Candidate plugin .so")
    parser.add_argument("--fixtures", type=Path, required=True, help="Directory of PNG/JPEG/BMP images")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    args = parser.parse_args()
    paths = sorted(p for p in args.fixtures.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error("No images in fixture directory")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs_before = {p.name: sha256(p) for p in paths}
    manifest = {}
    for label, engine, plugins in (("control", args.control, args.control_plugin),
                                   ("candidate", args.candidate, args.plugin)):
        cmd = [str(v.resolve()) for v in (args.runner, engine, args.fixtures, args.output / label, *plugins)]
        manifest[label] = {"argv": cmd, "engine_sha256": sha256(engine),
                           "plugins_sha256": [sha256(p) for p in plugins]}
        subprocess.run(cmd, check=True)
    report = compare(args.output / "control", args.output / "candidate", paths)
    if any(inputs_before[x["image"]] != x["image_sha256"] for x in report["images"]):
        raise RuntimeError("Input images changed during this run")
    report.update(engines=manifest, runner_sha256=sha256(args.runner), threshold=0.25,
                  shape=[1, 300, 6], dtype="float32", bit_exact_required=True, executions_per_input=2)
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    totals = report["totals"]
    print(json.dumps(totals, indent=2))
    return int(totals["bit_differences"] > 0 or totals["detections_identical_images"] != len(paths))


if __name__ == "__main__":
    sys.exit(main())
