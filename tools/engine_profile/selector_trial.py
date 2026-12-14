"""Constrain a YOLO26m TensorRT 8.6.1 rebuild to selected FP16 convolution tactics.

Example: python3 selector_trial.py artifacts/yolo26m-sub3/selected NEW_DIR --swap 2=next
Use --swap 13=0x... to retest a specific alternative from choices.jsonl.
Without --swap this replays the control. No timing cache is read or changed.
Only writes trial.engine if the full detailed Inspector check passes. Always
compare the candidate's CUPTI trace and bitwise outputs separately before use.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path


# Keys are the one-based CUPTI launch numbers for this exact engine.
TARGETS = {2: 8, 6: 12, 7: 13, 8: 14, 9: 15, 13: 19, 25: 31}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def tactic(algorithm):
    return f"0x{algorithm.algorithm_variant.tactic & ((1 << 64) - 1):016x}"


def layout(context, algorithm):
    desc = []
    for i in range(context.num_inputs + context.num_outputs):
        info = algorithm.get_algorithm_io_info(i)
        desc.append((str(info.dtype), str(info.tensor_format), tuple(info.strides),
                     info.vectorized_dim, info.components_per_element))
    return algorithm.algorithm_variant.implementation, desc


def audit(reference, trial, requested):
    """Accept only exact inspector equality outside the requested tactic fields."""
    problems, changed = [], {}
    before, after = reference["Layers"], trial["Layers"]
    if len(before) != len(after) or reference["Bindings"] != trial["Bindings"]:
        return ["Layer count or bindings changed"], changed
    by_index = {TARGETS[k]: k for k in requested}
    for i, (a, b) in enumerate(zip(before, after)):
        keys = {x for x in a.keys() | b.keys() if x not in b or x not in a or a[x] != b[x]}
        k = by_index.get(i)
        if k is not None:
            wanted = requested[k]
            actual = b.get("TacticValue")
            if not actual or a["TacticValue"] == actual or wanted not in ("next", actual):
                problems.append(f"K{k}: requested {wanted}, obtained {actual}")
            else:
                changed[k] = {t: [a.get(t), b.get(t)] for t in ("TacticValue", "TacticName")}
            keys -= {"TacticValue", "TacticName"}
        if keys:
            problems.append(f"Inspector {i} {a['Name']}: changed {sorted(keys)}")
    return problems, changed


def make_selector(trt, layers, requested, output):
    reference = {x["Name"]: x["TacticValue"] for x in layers}
    focus = {layers[i]["Name"]: k for k, i in TARGETS.items()}

    class Selector(trt.IAlgorithmSelector):
        def __init__(self):
            super().__init__()
            self.forced = {}

        def select_algorithms(self, context, choices):
            name = context.name
            before = reference.get(name)
            k = focus.get(name)
            ids = [tactic(a) for a in choices]
            eligible = [i for i, value in enumerate(ids) if value == before]
            record = dict(name=name, kernel=k, original=before, count=len(ids),
                          original_count=len(eligible))
            if k is not None:
                signatures = [layout(context, a) for a in choices]
                original = [signatures[i] for i in eligible]
                compatible = [i for i, sig in enumerate(signatures)
                              if sig in original and ids[i] != before]
                compatible.sort(key=lambda i: choices[i].timing_msec)
                record["options"] = [
                    dict(tactic=ids[i], ms=a.timing_msec, workspace=a.workspace_size,
                         compatible=i in compatible, signature=signatures[i])
                    for i, a in enumerate(choices)]
                if k in requested:
                    wanted = requested[k]
                    valid = [i for i in compatible if wanted in ("next", ids[i])]
                    if valid:
                        eligible = valid[:1]
                        self.forced[k] = ids[eligible[0]]
            # Some auxiliary contexts have no Inspector entry. Leave these to
            # the builder, and reject any resulting drift in the final audit.
            record["allowed"] = [ids[i] for i in eligible]
            print(json.dumps(record), file=output, flush=True)
            if k is not None:
                print(f"K{k}: {len(compatible)} alternatives, allowed {record['allowed']}", flush=True)
            return eligible or list(range(len(choices)))

        def report_algorithms(self, contexts, choices):
            print(json.dumps(dict(final=[dict(name=c.name, tactic=tactic(a), ms=a.timing_msec)
                                         for c, a in zip(contexts, choices)])), file=output, flush=True)

    return Selector()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="selected/ with original Inspector, ONNX and plugin")
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--swap", action="append", default=[], metavar="KERNEL=next|0xTACTIC")
    args = parser.parse_args()
    requested = {}
    for pair in args.swap:
        number, _, value = pair.partition("=")
        if not number.isdigit() or int(number) not in TARGETS or int(number) in requested:
            parser.error(f"Invalid or duplicate kernel: {number}")
        if value != "next" and not (value.startswith("0x") and len(value) == 18):
            parser.error("Use next or a full 64-bit hex tactic value")
        requested[int(number)] = value.lower()

    import tensorrt as trt
    if trt.__version__ != "8.6.1":
        parser.error("Only TensorRT 8.6.1 is supported")
    src, out = args.source, args.out
    baseline = json.loads((src / "fast.layers.json").read_text())
    onnx, plugin = src / "optimized.onnx", src / "libyolo.so"
    hashes = {x.name: sha(x) for x in [src / "fast.engine", onnx, plugin, src / "fast.layers.json"]}
    expected = json.loads((src / "fast.build.json").read_text())
    for file, key in [("fast.engine", "engine"), (onnx.name, "onnx"), (plugin.name, "plugin")]:
        if hashes[file] != expected[key + "_sha256"]:
            parser.error(f"Wrong SHA256 for {file}")
    if not hashes["fast.engine"].startswith("cf4b88af") or len(baseline["Layers"]) != 175:
        parser.error("Different engine. Recheck kernel indices before use")
    out.mkdir(parents=True, exist_ok=False)
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    library = ctypes.CDLL(str(plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    reader = trt.OnnxParser(network, logger)
    if not reader.parse_from_file(str(onnx.resolve())):
        raise RuntimeError([str(reader.get_error(i)) for i in range(reader.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    config.builder_optimization_level = 3
    config.avg_timing_iterations = 8
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    with (out / "choices.jsonl").open("x") as log:
        selector = make_selector(trt, baseline["Layers"], requested, log)
        config.algorithm_selector = selector
        plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    text = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (out / "trial.layers.json").write_text(text)
    errors, diff = audit(baseline, json.loads(text), requested)
    for k in requested:
        if k not in selector.forced or selector.forced[k] != diff.get(k, {}).get("TacticValue", [None, None])[1]:
            errors.append(f"K{k}: did not verify selector choice")
    summary = dict(requested=requested, forced=selector.forced, changed=diff, errors=errors,
                   source_sha256=hashes, trial_sha256=hashlib.sha256(plan).hexdigest())
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    if errors:
        raise SystemExit(f"Rejected with {len(errors)} mismatches, see {out}/audit.json")
    (out / "trial.engine").write_bytes(bytes(plan))
    print(json.dumps(diff, indent=2))


if __name__ == "__main__":
    main()
