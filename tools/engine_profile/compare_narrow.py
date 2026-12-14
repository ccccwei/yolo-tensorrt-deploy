"""Compare the four narrow convolutions and SPPF with matched CUPTI and NCU captures.

Input can be the working directory or its compressed archive. Kernel positions are
specific to these engines. Reject a change of dispatch order, shapes or symbols.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean, median

from join_ncu import number, DURATION, READ, WRITE
from ncu_summary import COLUMNS, UNITS

CHANGES = (6, 7, 8, 9, 52)
SIG = ("kernel", "grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z",
       "registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes")


def load(path):
    return path.read_bytes() if path.exists() else gzip.decompress(Path(str(path) + ".gz").read_bytes())


def rows(path, delimiter=","):
    return list(csv.DictReader(io.StringIO(load(path).decode()), delimiter=delimiter))


def trace(path):
    frames = {}
    for row in rows(path, "\t"):
        frames.setdefault(int(row["request"]), []).append(row)
    if sorted(frames) != list(range(1, 65)) or rows(Path(str(path)+".copies.tsv"), "\t"):
        raise ValueError(f"{path}: expected 64 requests without data transfers")
    signature, times = None, {k: [] for k in CHANGES}
    for frame in frames.values():
        frame.sort(key=lambda r: int(r["start_ns"]))
        current = [tuple(r[key] for key in SIG) for r in frame]
        if len(frame) != 167 or (signature and signature != current) or len({r['stream'] for r in frame}) != 1:
            raise ValueError(f"{path}: inconsistent launch sequence")
        signature = current
        for k in CHANGES:
            r = frame[k - 1]
            times[k].append((int(r["end_ns"]) - int(r["start_ns"])) / 1000)
    return signature, times


def check_counters(directory, signature, expected):
    meta = json.loads(load(directory / "status.json"))
    args = meta["command"]
    if (meta["result"] != "success" or meta["sha256"] != expected or meta["captured"] != 167 or
            any(args[args.index(key)+1] != val for key, val in [
                ("--clock-control","none"), ("--cache-control","none"), ("--replay-mode","kernel")])):
        raise ValueError(f"{directory}: incorrect capture inputs")
    raw, counts = rows(directory / "raw.csv"), rows(directory / "counters.csv")
    units = raw.pop(0)
    if any(units[k] != v for k, v in {**UNITS, READ: "byte", WRITE: "byte", DURATION: "nsecond"}.items()):
        raise ValueError("Wrong units")
    if len(counts) != 167 or len(raw) != 167:
        raise ValueError("Missing NCU records")
    for i, (r, c, sig) in enumerate(zip(raw, counts, signature)):
        if (int(r["ID"]) != i + int(raw[0]["ID"]) or int(c["kernel_index"]) != i+1
                or c["Kernel Name"] != sig[0] or r["Kernel Name"] != sig[0]
                or any(r[k] != c[k] for k in meta["metrics"])):
            raise ValueError(f"{directory}: unmatched NCU record {i+1}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--archive", action="store_true")
    a = parser.parse_args()
    saved, results, signatures = [], [], {}
    manifest = json.loads(load(a.source / "ncu-paired/inputs.json"))
    saved.append("ncu-paired/inputs.json")
    for im in ("bus", "zidane"):
        for variant in ("fast", "combo"):
            tag = f"final-{variant}-{im}.tsv"
            sig, times = trace(a.source / tag)
            if signatures.setdefault(variant, sig) != sig:
                raise ValueError(f"Input changed the dispatch in {tag}")
            name = "ncu-" + ("" if variant == "fast" else "combo-") + im
            d = a.source / name
            expected = {Path(info["path"]).name: info["sha256"] for info in (
                manifest["engines"][variant], manifest["plugins"][variant], manifest["tensors"][im])}
            expected["kernel_trace"] = json.loads(load(a.source / "ncu-bus/status.json"))["sha256"]["kernel_trace"]
            counts = check_counters(d, sig, expected)
            if a.archive:
                report_hash = hashlib.sha256((d / "capture.ncu-rep").read_bytes()).hexdigest()
                if report_hash != json.loads(load(d / "status.json"))["report_sha256"]:
                    raise ValueError("Report changed")
            saved.extend([tag, tag+".copies.tsv", *[name+"/"+f for f in
                          ("raw.csv", "counters.csv", "capture.log", "status.json")]])
            for k in CHANGES:
                c = counts[k-1]
                row = dict(image=im, variant=variant, kernel=k, graph_mean_us=round(fmean(times[k]), 6),
                           graph_median_us=round(median(times[k]), 6), ncu_us=number(c[DURATION])/1000,
                           read_B=number(c[READ], integer=True), write_B=number(c[WRITE], integer=True),
                           global_load_sectors=number(c["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"], integer=True),
                           l2_sectors=number(c["lts__t_sectors.sum"], integer=True),
                           tensor_instructions=number(c["sm__inst_executed_pipe_tensor.sum"], integer=True))
                row.update({field: number(c[key]) for field, key in COLUMNS.items()})
                results.append(row)
    changed = tuple(i for i, (x, y) in enumerate(zip(signatures['fast'], signatures['combo']), 1) if x != y)
    if changed != CHANGES or any("yolo_narrow" not in signatures["combo"][k-1][0] for k in range(6, 10)) \
            or "yolo_sppf" not in signatures["combo"][51][0]:
        raise ValueError(f"Unexpected dispatch change: {changed}")
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output/"comparison.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    if a.archive:
        for name in saved:
            data = load(a.source / name).replace((str(Path.cwd())+"/").encode(), b"")
            if not name.endswith(".json"):
                data = gzip.compress(data, mtime=0)
                name += ".gz"
            file = a.output / name
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as dest:
                dest.write(data)


if __name__ == "__main__":
    main()
