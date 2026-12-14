"""Audit the two static graph traces and the SM86 plugin disassembly, offline.

Use the 159-launch baseline's measured NCU counts only for the matching old
kernel symbols. New HMMA totals are structural estimates, not new NCU data.
"""

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import median

from compare_narrow import SIG, load, rows

# 1-based CUPTI positions, matched to the two Inspector dumps. Exclude
# model.6/cv1, which changed TensorRT tactic and is not in the plugin .so.
GROUPS = [
    ("model.2 front", (3, 4), (3,)),
    ("model.4 entry", (12,), (11,)),
    ("model.4 dual", (13, 14, 19), (12,)),
    ("model.4 3x3", (15, 16, 17, 18), (13, 14, 15, 16)),
    ("model.4 inner", (20, 21), (17,)),
    ("model.4 exit", (22,), (18,)),
    ("model.6 dual", (25, 26, 31), (21,)),
    ("model.6 inner", (32, 33), (26,)),
    ("model.6 exit", (34,), (27,)),
    ("model.10 softmax", (58,), (51,)),
    ("model.11-13 upsample", (68, 69, 70), (61,)),
    ("model.13 dual", (71, 72, 77), (62,)),
    ("model.13 inner", (78, 79), (67,)),
    ("model.13 exit", (80,), (68,)),
    ("model.16 3x3", (83, 84, 85, 86), (71, 72, 73, 74)),
    ("model.19 entry", (90, 91), (78,)),
    ("model.19 dual", (92, 93, 98), (79,)),
    ("model.19 inner", (99, 100), (84,)),
    ("model.19 exit", (101,), (85,)),
    ("model.22 softmax", (113,), (97,)),
]


def trace(path, size):
    launches = rows(path, "\t")
    copies = rows(Path(str(path) + ".copies.tsv"), "\t")
    if copies or len(launches) != 64 * size or len({(r["context"], r["stream"]) for r in launches}) != 1:
        raise ValueError(f"{path}: expected 64 single-stream frames and no copies")
    signature = [tuple(r[k] for k in SIG) for r in launches[:size]]
    times = [[] for _ in signature]
    previous = -1
    for index, r in enumerate(launches):
        frame, pos = divmod(index, size)
        start, end = int(r["start_ns"]), int(r["end_ns"])
        if (
            int(r["request"]) != frame + 1
            or start <= previous
            or end <= start
            or tuple(r[k] for k in SIG) != signature[pos]
        ):
            raise ValueError(f"{path}: invalid launch at frame {frame + 1}, K{pos + 1}")
        times[pos].append(end - start)
        previous = start
    return [None, *signature], [0, *(median(t) / 1000 for t in times)]


def estimate(symbol, asm):
    # These exact kernels unroll all matmuls. Reject a changed control flow
    # instead of treating a loop or conditional MMA as a static instruction.
    body = asm[symbol[0]]
    code = re.findall(r"/\*([0-9a-f]+)\*/\s+([^/;\n]+?)\s*;", body)
    ops = [(int(pc, 16), op.strip()) for pc, op in code]
    if not ops or not any(op == "EXIT" for _, op in ops):
        raise ValueError("Missing disassembly")
    mma = [pc for pc, op in ops if op.startswith("HMMA.16816.F16 ")]
    if not mma:
        if "yolo_softmax" not in symbol[0]:
            raise ValueError("Missing HMMA")
        return 0
    for pc, op in ops:
        if pc > mma[-1]:
            break
        if "BRA" in op:
            target = int(op.split()[-1], 16)
            if not pc < target <= mma[0]:
                raise ValueError(f"Branch across HMMA: {op}")
        elif "EXIT" in op or "CALL" in op or ("HMMA" in op and not op.startswith("HMMA.16816.F16 ")):
            raise ValueError(f"Unexpected instruction {op}")
    return len(mma) * math.prod(int(v) for v in symbol[1:7]) // 32


def rank_kernels(timings, launches):
    """Weight both image traces equally, keeping distinct invocations of the same symbol."""
    totals = {name: sum(values) for name, values in timings.items()}
    order = sorted(range(1, len(launches)), key=lambda i: -sum(t[i] for t in timings.values()))
    for rank, i in enumerate(order, 1):
        row = {"rank": rank, "kernel_index": i}
        for name, values in timings.items():
            row[name + "_us"] = values[i]
            row[name + "_share_pct"] = round(100 * values[i] / totals[name], 4)
        row.update(zip(SIG, launches[i]))
        yield row


def write_csv(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("traces", "baseline", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--ranking", type=Path, help="Also rank all 143 fused kernel launches by CUPTI time")
    a = p.parse_args()
    sections = re.split(r"Function : (\S+)\n", load(a.traces / "tuned.sass").decode())
    asm = dict(zip(sections[1::2], sections[2::2]))
    results, signatures, timings = [], {}, {}
    for image in ("bus", "zidane"):
        old, t0 = trace(a.traces / f"previous-{image}.tsv", 159)
        new, t1 = trace(a.traces / f"fused-{image}.tsv", 143)
        timings[image] = t1
        for v, seq in (("old", old), ("new", new)):
            if signatures.setdefault(v, seq) != seq:
                raise ValueError(f"Dispatch changed with input: {v}")
        ncu = [None, *rows(a.baseline / f"tail-{image}.csv")]
        if len(ncu) != len(old) or any(tuple(ncu[i][k] for k in SIG) != old[i] for i in range(1, 160)):
            raise ValueError("Baseline does not match the old NCU launches")
        for label, before, after in GROUPS:
            results.append(
                {
                    "image": image,
                    "group": label,
                    "previous": " ".join(map(str, before)),
                    "fused": " ".join(map(str, after)),
                    "previous_us": round(sum(t0[i] for i in before), 4),
                    "fused_us": round(sum(t1[i] for i in after), 4),
                    "previous_ncu_tensor": sum(int(ncu[i]["tensor_instructions"]) for i in before),
                    "fused_estimated_hmma": sum(estimate(new[i], asm) for i in after),
                }
            )
        ids0 = {i for _, idx, _ in GROUPS for i in idx} | {24}
        ids1 = {i for _, _, idx in GROUPS for i in idx} | {20}
        if [v for i, v in enumerate(old) if i not in ids0] != [v for i, v in enumerate(new) if i not in ids1]:
            raise ValueError("An unrelated kernel changed. Recheck index mapping.")
    write_csv(a.output, results)
    if a.ranking:
        write_csv(a.ranking, list(rank_kernels(timings, signatures["new"])))


if __name__ == "__main__":
    main()
