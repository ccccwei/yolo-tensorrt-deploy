"""Validate all three model.2 outputs against the separate FP16 HWC8 plugins.

From repository root, point PYTHONPATH at both the TensorRT wheel and
tools/engine_plugins, then supply OLD.onnx NEW.onnx COMBINED.so OUTPUT.json.
"""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from check_projection_graph import build, descriptor, runner
from check_projections import compare

OLD = (("/model.2/cv1/Projection", "YoloProjection"), ("/model.2/m.0/Dual", "YoloDual"))
NEW = (("/model.2/Front", "YoloFront"),)


def extract(model, specs):
    nodes = {node.name: node for node in model.graph.node}
    ops = [nodes[key] for key, _ in specs]
    for node, (_, expected) in zip(ops, specs, strict=True):
        if node.domain != "yolo.deploy" or node.op_type != expected or node.attribute:
            raise ValueError(f"Unexpected plugin at {node.name}")
    features = [ops[0].input[0]]
    outputs = [name for node in ops for name in node.output]
    if len(outputs) != 3 or (len(ops) == 2 and ops[1].input[0] != outputs[0]):
        raise ValueError("Unexpected model.2 connectivity")
    needed = [name for node in ops for name in node.input[1:]]
    if len(needed) != 2:
        raise ValueError("Expected two coefficient banks")
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    weights = [tensors[name] for name in needed]
    for tensor, count in zip(weights, (16512, 4160), strict=True):
        if list(tensor.dims) != [count] or tensor.data_type != TensorProto.FLOAT:
            raise ValueError(f"Unexpected coefficients at {tensor.name}")
    dims = dict(zip(features + outputs, [[1, c, 160, 160] for c in (128, 128, 32, 32)], strict=True))

    def info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims[name])

    graph = helper.make_graph(ops, "front", list(map(info, features)), list(map(info, outputs)), weights)
    tiny = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(tiny)
    return tiny, (features, outputs, dims)


def check(args):
    import tensorrt as trt
    ref, bounds = extract(onnx.load(args.source), OLD)
    new, new_bounds = extract(onnx.load(args.candidate), NEW)
    if bounds != new_bounds or ref.graph.initializer != new.graph.initializer:
        raise ValueError("Graph names, dimensions or weights differ")
    inputs, outputs, dims = bounds
    logger = trt.Logger(trt.Logger.ERROR)
    cuda = ct.CDLL("libcudart.so")
    library = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL)
    runtime = trt.Runtime(logger)
    builder = trt.Builder(logger)
    paths = (args.source, args.candidate, args.library)
    result = dict(seed=args.seed, tensorrt=trt.__version__, numpy=np.__version__, samples=[],
                  distribution="FP32 standard normal cast to FP16 HWC8", dimensions=dims,
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  values=0, nonfinite_pairs=0, bitwise_mismatched_values=0)
    rng = np.random.default_rng(args.seed)
    with ExitStack() as stack:
        engines, runners = [], []
        for tag, tiny, specs in [("old", ref, OLD), ("new", new, NEW)]:
            engine, layers = build(trt, logger, builder, runtime, tiny, b"")
            if [v["PluginType"] for v in layers if "PluginType" in v] != [kind for _, kind in specs]:
                raise ValueError(f"Unexpected plugin types in {tag} graph")
            engines.append(engine)
            result[tag] = list(map(descriptor, layers))
            runners.append(runner(stack, cuda, trt, engine, inputs, outputs, dims))
        for _ in range(args.samples):
            x = rng.standard_normal((160, 160, 128), dtype=np.float32).astype(np.float16)
            before, after = [fn({inputs[0]: x}) for fn in runners]
            sample = dict(input_sha256=hashlib.sha256(x).hexdigest(), outputs={})
            for name in outputs:
                stats = compare(before[name], after[name])
                stats["control_sha256"] = hashlib.sha256(before[name]).hexdigest()
                stats["candidate_sha256"] = stats.pop("sha256")
                sample["outputs"][name] = stats
                for key in ("values", "bitwise_mismatched_values", "nonfinite_pairs"):
                    result[key] += stats[key]
            result["samples"].append(sample)
        runners.clear()
    result["passed"] = not result["nonfinite_pairs"] and not result["bitwise_mismatched_values"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "candidate", "library", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0 or args.out.exists():
        parser.error("Use positive sample count, nonnegative seed and a new destination")
    report = check(args)
    with args.out.open("x") as fd:
        json.dump(report, fd, indent=2, allow_nan=False)
        fd.write("\n")
    print(report["bitwise_mismatched_values"], "differences out of", report["values"],
          "nonfinite pairs", report["nonfinite_pairs"])
    raise SystemExit(0 if report["passed"] else 1)
