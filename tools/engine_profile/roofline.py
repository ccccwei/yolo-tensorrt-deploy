"""Join the fixed TRT 8.6 YOLO26m fast-engine profile and CUPTI traces, using logical tensor traffic.

This engine-specific model is deliberately separate from measured NCU counters.
Reject unknown layer/kernel signatures instead of guessing by elapsed time.
"""
import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

PLUGIN = {"YoloRgbStem": "yolo_stem7rgbStem", "YoloDwSilu": "yolo_depthwise9depthwise",
          "YoloSppfHWC8": "yolo_sppf4sppf", "YoloQkvPackHWC8": "yolo_attention4pack"}
SYMBOL = {"PointWiseV2": "generatedNativePointwise", "CaskSoftMaxV2": "xmma_softmax",
          "Reformat": "permutationKernel|cuInt8|genericReformat", "Resize": "ResizeVectorized"}
NOMINAL_TF = 28 * 4 * 128 * 2 * 1.777 / 1000
NOMINAL_GB = 360.048


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    if not path.exists():
        return gzip.decompress(Path(str(path) + ".gz").read_bytes()).decode()
    return path.read_text()


def rows(path, delimiter=","):
    return list(csv.DictReader(read(path).splitlines(), delimiter=delimiter))


def write(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def traces(folder):
    signatures = None
    report, times = {}, defaultdict(list)
    for mode in ("graph", "enqueue"):
        for image in ("bus", "zidane"):
            tag = f"{mode}-{image}"
            requests = defaultdict(list)
            for row in rows(folder / (tag + ".tsv"), "\t"):
                requests[int(row["request"])].append(row)
            require(sorted(requests) == list(range(1, 33)), tag + ": need 32 complete requests")
            require(not rows(folder / (tag + ".tsv.copies.tsv"), "\t"), tag + ": unexpected CUDA memcpy")
            spans, gaps = [], []
            for launches in requests.values():
                require(len({(k["stream"], k["context"]) for k in launches}) == 1, "Expected one stream")
                sig = [{k: v for k, v in x.items() if k not in
                        {"request", "start_ns", "end_ns", "context", "stream", "correlation"}} for x in launches]
                if signatures is None:
                    signatures = sig
                require(sig == signatures and len(sig) == 167, f"{tag}: kernel order or geometry changed")
                start = end = int(launches[0]["start_ns"])
                gap, durations = 0, []
                for k in launches:
                    t, u = int(k["start_ns"]), int(k["end_ns"])
                    require(u > t >= start, "Invalid timestamps")
                    gap += max(0, t - end)
                    end = max(end, u)
                    durations.append((u - t) / 1000)
                spans.append((end - start) / 1000)
                gaps.append(gap / 1000)
                times[mode].append(durations)
            report[tag] = dict(requests=len(spans), median_span_us=median(spans), median_gap_us=median(gaps),
                               mean_span_us=mean(spans), mean_gap_us=mean(gaps))
    return signatures, times, report


def align(layers, profile, kernels):
    """Yield consecutive slices. Ordinal + tactic + shape/order checks guard repeated kernel symbols."""
    names = [x["Name"] for x in layers]
    require(names == [x["name"] for x in profile] and len(set(names)) == len(names), "Engine/profile mismatch")
    j = 0
    for i, (layer, timing) in enumerate(zip(layers, profile)):
        kind = layer["LayerType"]
        if kind in ("Constant", "NoOp"):
            require(timing["averageMs"] == 0, "Unexpected work at " + layer["Name"])
            continue
        require(j < len(kernels) and timing["averageMs"] > 0, "Invalid active layer")
        start = j
        symbol = kernels[j]["kernel"]
        tactic = layer.get("TacticName")
        if tactic:
            require(tactic in symbol, f"Tactic mismatch at kernel {j+1}")
            if tactic.endswith("_aACCESS") and layer.get("Activation") == "GENERIC":
                require(layer.get("PointWiseExpressionOperations") and j + 1 < len(kernels)
                        and kernels[j+1]["kernel"] == "generatedNativePointwise", "Missing epilogue")
                j += 1
        elif kind == "Myelin":
            require(i == len(layers)-1 and len(kernels)-j == 12 and
                    all(k["kernel"].startswith("__myl_") for k in kernels[j:]), "Unexpected Myelin tail")
            j = len(kernels)-1
        elif kind == "PluginV2":
            require(PLUGIN[layer["PluginType"]] in symbol, f"Plugin mismatch at {j+1}")
        else:
            require(re.search(SYMBOL[kind], symbol), f"{kind} mismatch at {j+1}")
        j += 1
        yield i, layer, timing, start, j
    require(j == len(kernels), "Unmatched kernel(s)")


def cost(layer):
    """Logical engine-layer boundary. Unknown/non-MAC work has zero counted FLOPs, not zero cost."""
    ins, outs = layer["Inputs"], layer["Outputs"]
    size = 0
    for tensor in ins + outs:
        fmt = tensor["Format/Datatype"]
        require("FP16" in fmt or "FP32" in fmt, fmt)
        size += math.prod(tensor["Dimensions"]) * (2 if "FP16" in fmt else 4)
    elements = math.prod(outs[0]["Dimensions"])
    mac = weights = 0
    group = layer.get("PluginType", layer["LayerType"])
    if layer.get("ParameterType") == "Convolution":
        w, b = layer["Weights"], layer["Bias"]
        require(w["Type"] == b["Type"] == "Half", "Expected FP16 coefficients")
        weights = (w["Count"] + b["Count"]) * 2
        mac = elements * w["Count"] // layer["OutMaps"]
        require(mac == elements * math.prod(layer["Kernel"]) * ins[0]["Dimensions"][1] // layer["Groups"],
                "Inconsistent convolution geometry")
        group = "Conv" + "x".join(map(str, layer["Kernel"]))
    elif layer.get("ParameterType") == "MatrixMultiply":
        k = ins[0]["Dimensions"][-2 if layer["MatrixOpA"] == "TRANSPOSE" else -1]
        require(k == ins[1]["Dimensions"][-1 if layer["MatrixOpB"] == "TRANSPOSE" else -2], "Bad GEMM K")
        mac = elements * k
    elif group == "YoloRgbStem":
        mac = elements * 27
    elif group == "YoloDwSilu":
        mac = elements * 9
    return group, 2 * mac, size + weights, weights


def calibrate(folder):
    rates = defaultdict(list)
    for r in rows(folder / "calibration.csv"):
        rate = float(r["rate"])
        require(rate > 0 and math.isfinite(rate), "Invalid calibration")
        rates[r["benchmark"]].append(rate)
    require(set(rates) == {"copy_uint4", "gemm_fp16_acc16", "gemm_fp16_acc32"}
            and all(len(v) == 9 for v in rates.values()), "Incomplete calibration")
    return {k: dict(median=median(v), low=min(v), high=max(v)) for k, v in rates.items()}


def aggregate(layers):
    fields = ["flops", "logical_bytes", "trace_us", "profile_us", "nominal_us", "reference_us"]
    return {"layers": len(layers), **{k: round(sum(x[k] for x in layers), 6) for k in fields}}


def build(folder, dest):
    rates = calibrate(folder)
    compute = rates["gemm_fp16_acc16"]["median"]
    bandwidth = rates["copy_uint4"]["median"]
    signatures, times, report = traces(folder)
    occ = rows(folder / "occupancy.csv")
    require(len(occ) == len(signatures), "Incomplete occupancy rows")
    kernel_rows = []
    for i, (k, o) in enumerate(zip(signatures, occ)):
        require(int(o["kernel_index"]) == i+1 and o["kernel"] == k["kernel"]
                and int(o["grid_blocks"]) == math.prod(int(k[f"grid_{a}"]) for a in "xyz")
                and int(o["threads_per_block"]) == math.prod(int(k[f"block_{a}"]) for a in "xyz")
                and all(k[field] == o[field] for field in ("registers_per_thread", "static_shared_bytes",
                                                          "dynamic_shared_bytes")), "Occupancy mismatch")
        kernel_rows.append(dict(layer_id=None, **o, **{f"{mode}_us": round(mean(t[i] for t in trials), 6)
                                                      for mode, trials in times.items()}))
    inspector = json.loads(read(folder / "fast.layers.json"))["Layers"]
    profile = json.loads(read(folder / "fast.profile.json"))
    layers, groups = [], defaultdict(list)
    for index, layer, timing, start, end in align(inspector, profile[1:], signatures):
        layer_id = len(layers)+1
        for k in kernel_rows[start:end]:
            k["layer_id"] = layer_id
        group, f, b, weight = cost(layer)
        trial_us = [sum(t[start:end]) for t in times["graph"]]
        us = mean(trial_us)
        logic = b / 1e3 / bandwidth
        math_us = f / 1e6 / compute
        ref = max(logic, math_us)
        record = dict(layer_id=layer_id, inspector_index=index, first_kernel=start+1, last_kernel=end,
                      group=group, name=layer["Name"], flops=f, logical_bytes=b, embedded_weights_bytes=weight,
                      flop_per_byte=round(f / b, 5), profile_us=round(timing["averageMs"]*1000, 6),
                      trace_us=round(us, 6), trace_median_us=round(median(trial_us), 6),
                      model_tflops=round(f / us / 1e6, 5), logical_GBs=round(b / us / 1e3, 4),
                      nominal_us=round(max(f / 1e6 / NOMINAL_TF, b / 1e3 / NOMINAL_GB), 6),
                      compute_ref_us=round(math_us, 6), traffic_ref_us=round(logic, 6),
                      reference_us=round(ref, 6), residual_us=round(us - ref, 6),
                      reference_side=("compute" if math_us >= logic else "traffic") if f else "unpriced_math",
                      tactic=layer.get("TacticName", ""))
        groups[group].append(record)
        layers.append(record)
    totals = aggregate(layers)
    require((len(layers), totals["flops"], totals["logical_bytes"]) == (154, 69736448000, 456105368),
            "Unexpected fast-engine layout. Review the model assumptions before reuse.")
    summary = dict(profile_iters=profile[0]["count"], calibration=rates, nominal_tflops=NOMINAL_TF,
                   nominal_GBs=NOMINAL_GB, empirical_ridge_flop_per_byte=compute*1000/bandwidth,
                   traces=report, all_layers=totals, groups={k: aggregate(v) for k, v in groups.items()},
                   by_reference_side={s: aggregate([r for r in layers if r["reference_side"] == s])
                                      for s in ("compute", "traffic", "unpriced_math")},
                   limits=Counter(r["limiting_factors"] for r in kernel_rows))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "kernels.csv", kernel_rows)
    write(dest / "layers.csv", layers)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Experiment folder (plain or .gz files)")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    print(build(args.source, args.output))
