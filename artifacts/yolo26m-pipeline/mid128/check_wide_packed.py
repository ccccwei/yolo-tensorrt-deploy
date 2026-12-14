"""Compare twelve 128-channel 3x3 convolutions on FP16 HWC8 buffers against TensorRT.

Kernel indices refer to the previous 143-launch multiscale engine. The selected
directory must contain optimized.onnx, optimized.layers.json and optimized.cache.
Run after fuse_wide_packed.py, passing the rewritten ONNX, plugin library and a new report path.
"""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

if __package__:
    from .check_narrow import build, compare, run
else:
    from check_narrow import build, compare, run

SHAPE = (1, 128, 40, 40)


def extract(model, kernel, plugin):
    layer, start = (6, 22) if kernel < 26 else (13, 63) if kernel < 67 else (19, 80)
    block, residual = divmod(kernel - start, 2)
    root = f"/model.{layer}/m.0/m/m.{block}/"
    prefix = root + f"cv{residual + 1}/"
    nodes = [
        n
        for n in model.graph.node
        if n.name.startswith(prefix) or (residual and not plugin and n.name == root + "Add")
    ]
    kinds = ["Conv", "Sigmoid", "Mul"] + (["Add"] if residual else [])
    expected = [("yolo.deploy", "YoloWidePacked")] if plugin else [("", op) for op in kinds]
    if [(n.domain, n.op_type) for n in nodes] != expected:
        raise ValueError(f"K{kernel}: unexpected operators at {prefix}")
    names = {name for node in nodes for name in node.input}
    weights = [w for w in model.graph.initializer if w.name in names]
    inputs = [nodes[0].input[0]]
    if residual:
        inputs.append(nodes[0].input[2] if plugin else nodes[-1].input[0])
    output = nodes[-1].output[0]

    def value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, SHAPE)

    graph = helper.make_graph(nodes, f"K{kernel}", [value(x) for x in inputs], [value(output)], weights)
    tiny = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(tiny)
    return tiny, inputs, output


def check(args):
    import tensorrt as trt

    paths = [args.selected / name for name in ("optimized.onnx", "optimized.layers.json", "optimized.cache")]
    base = onnx.load(paths[0])
    original = json.loads(paths[1].read_text())["Layers"]
    timing = paths[2].read_bytes()
    candidate = onnx.load(args.candidate)
    cuda = ct.CDLL("libcudart.so")
    logger = trt.Logger(trt.Logger.ERROR)
    # Retain the plugin library throughout all engine and context lifetimes.
    _library = ct.CDLL(str(args.plugin.resolve()), mode=ct.RTLD_GLOBAL)
    runtime = trt.Runtime(logger)
    builder = trt.Builder(logger)
    report = {
        "tensorrt": trt.__version__,
        "numpy": np.__version__,
        "samples": args.samples,
        "seed": args.seed,
        "distribution": "standard normal cast to FP16, reset RNG per layer and engine",
        "sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths + [args.candidate, args.plugin]
        },
        "layers": [],
    }
    for kernel in (*range(22, 26), *range(63, 67), *range(80, 84)):
        reference, inputs, output = extract(base, kernel, False)
        trial, ins, out = extract(candidate, kernel, True)
        if ins != inputs or out != output:
            raise ValueError(f"K{kernel}: reference and plugin graph boundaries differ")
        conv = reference.graph.node[0].name
        (expected,) = [item for item in original if item["Name"].startswith(conv + " + ")]
        control, layers = build(trt, logger, builder, runtime, reference, timing)
        (actual,) = [item for item in layers if item.get("ParameterType") == "Convolution"]
        before = run(cuda, trt, control, inputs, output, args.seed, args.samples, SHAPE)
        test, plugins = build(trt, logger, builder, runtime, trial, timing)
        if len([item for item in plugins if item.get("PluginType") == "YoloWidePacked"]) != 1:
            raise ValueError(f"K{kernel}: missing YoloWidePacked plugin")
        after = run(cuda, trt, test, inputs, output, args.seed, args.samples, SHAPE)
        stats = compare(before, after)
        stats.update(
            kernel=kernel,
            conv=conv,
            inputs=inputs,
            output=output,
            expected_tactic=expected["TacticValue"],
            actual_tactic=actual["TacticValue"],
            tactic_match=(
                expected["TacticValue"] == actual["TacticValue"]
                and expected["TacticName"] == actual["TacticName"]
            ),
        )
        stats["passed"] = stats["tactic_match"] and not (
            stats["bitwise_mismatched_values"] or stats["nonfinite_pairs"]
        )
        report["layers"].append(stats)
        print(json.dumps(stats), flush=True)
        del control, test
    report["passed"] = all(row["passed"] for row in report["layers"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("selected", "candidate", "plugin", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0 or args.output.exists():
        parser.error("Need positive sample count, nonnegative seed and a new JSON path")
    result = check(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
