"""Bitwise-check positional encoding and attention bypass layouts with TensorRT.

Example from the repository root:
  PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python tools/engine_plugins/check_attention.py BASE.onnx CANDIDATE.onnx LIBRARY.so BASE.cache RESULT.json

Compare each native Conv+Add to the corresponding plugin including the
NCHW residual layout. Check both layout-only kernels against NumPy slices.
"""

import argparse
import ctypes as ct
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
from check_narrow import compare, cuda_call
from onnx import TensorProto, helper

SHAPE = (1, 256, 20, 20)
TACTIC = "0x004bc40835df5b89"


def build(logger, builder, runtime, model, nodes, inputs, outputs, timing):
    names = {x for n in nodes for x in n.input}
    weights = [w for w in model.graph.initializer if w.name in names]

    def io(tensors):
        return [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, spec[0]) for name, spec in tensors.items()
        ]

    graph = helper.make_graph(nodes, "attn", io(inputs), io(outputs), weights)
    tiny = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(tiny)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(tiny.SerializeToString()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for tensors, count, getter in [
        (inputs, net.num_inputs, net.get_input),
        (outputs, net.num_outputs, net.get_output),
    ]:
        for i in range(count):
            t = getter(i)
            t.dtype = trt.float16
            t.allowed_formats = 1 << int(tensors[t.name][1])
    cache = cfg.create_timing_cache(timing)
    if not cfg.set_timing_cache(cache, False):
        raise RuntimeError("Timing cache rejected")
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("Could not build attention subgraph")
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("Could not load attention subgraph")
    for name, (shape, fmt) in {**inputs, **outputs}.items():
        if (
            tuple(engine.get_tensor_shape(name)) != shape
            or engine.get_tensor_format(name) != fmt
            or engine.get_tensor_dtype(name) != trt.float16
        ):
            raise ValueError(f"Wrong physical binding for {name}")
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    return engine, json.loads(info)["Layers"]


def run(cuda, engine, samples, outputs):
    ctx = engine.create_execution_context()
    if ctx is None:
        raise RuntimeError("Could not create execution context")
    with ExitStack() as stack:
        ptrs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            ptr = ct.c_void_p()
            cuda_call(
                cuda.cudaMalloc, ct.byref(ptr), ct.c_size_t(int(np.prod(engine.get_tensor_shape(name))) * 2)
            )
            stack.callback(cuda_call, cuda.cudaFree, ptr)
            ptrs[name] = ptr
        results = {
            name: np.empty((len(samples), int(np.prod(shape))), np.float16)
            for name, (shape, _) in outputs.items()
        }
        for i, sample in enumerate(samples):
            for name, buf in sample.items():
                cuda_call(
                    cuda.cudaMemcpy, ptrs[name], ct.c_void_p(buf.ctypes.data), ct.c_size_t(buf.nbytes), 1
                )
            for name, result in results.items():
                cuda_call(cuda.cudaMemset, ptrs[name], 255, ct.c_size_t(result[i].nbytes))
            if not ctx.execute_v2([p.value for p in ptrs.values()]):
                raise RuntimeError("Execution failed")
            for name, result in results.items():
                cuda_call(
                    cuda.cudaMemcpy,
                    ct.c_void_p(result[i].ctypes.data),
                    ptrs[name],
                    ct.c_size_t(result[i].nbytes),
                    2,
                )
    return results


def check(args):
    _library = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL)
    cuda = ct.CDLL("libcudart.so")
    logger = trt.Logger(trt.Logger.ERROR)
    builder, runtime = trt.Builder(logger), trt.Runtime(logger)
    old, new = onnx.load(args.source), onnx.load(args.candidate)
    old_nodes = {n.name: n for n in old.graph.node}
    new_nodes = {n.name: n for n in new.graph.node}
    timing = args.cache.read_bytes()
    hwc = trt.TensorFormat.HWC8
    linear = trt.TensorFormat.LINEAR
    report = {
        "seed": 23,
        "samples": 8,
        "cases": {},
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [args.source, args.library, args.cache]
        },
    }
    report["candidate_sha256"] = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
    rng = np.random.default_rng(23)

    def test(model, nodes, inputs, outputs, samples):
        engine, layers = build(logger, builder, runtime, model, nodes, inputs, outputs, timing)
        return run(cuda, engine, samples, outputs), layers

    for index, part in [(10, "m/m.0/"), (22, "m.0/m.0.1/")]:
        base = f"/model.{index}/"
        prefix = base + part + "attn/"
        plugin = new_nodes[prefix + "PeAdd"]
        x, _, z = plugin.input
        y = plugin.output[0]
        # The native layer receives a reformatted residual. The plugin consumes
        # the preceding matrix product directly in linear NCHW format.
        outputs = {y: (SHAPE, hwc)}
        data = [
            {k: rng.standard_normal((400, 256), dtype=np.float32).astype(np.float16) for k in (x, z)}
            for _ in range(report["samples"])
        ]
        native = [old_nodes[prefix + s] for s in ("pe/conv/Conv", "Add")]
        a, before = test(old, native, {x: (SHAPE, hwc), z: (SHAPE, hwc)}, outputs, data)
        if len(before) != 1 or before[0]["TacticValue"] != TACTIC:
            raise ValueError(f"Unexpected PE tactic {before}")
        trial = [{x: d[x], z: d[z].T.copy()} for d in data]
        b, after = test(new, [plugin], {x: (SHAPE, hwc), z: (SHAPE, linear)}, outputs, trial)
        report["cases"][f"pe{index}"] = dict(**compare(a[y], b[y]), before=before, after=after)
        cut, join = [new_nodes[base + k] for k in ("AttentionSlice", "AttentionJoin")]
        x, z = join.input
        y, u = cut.output[0], join.output[0]
        nc = 256 if index == 10 else 512
        outputs = {y: (SHAPE, hwc), u: ((1, nc + 256, 20, 20), hwc)}
        data = [
            {
                x: rng.standard_normal((400, 512), dtype=np.float32).astype(np.float16),
                z: rng.standard_normal((400, 256), dtype=np.float32).astype(np.float16),
            }
            for _ in range(report["samples"])
        ]
        b, layers = test(new, [cut, join], {x: ((1, 512, 20, 20), hwc), z: (SHAPE, hwc)}, outputs, data)
        ref1 = np.stack([d[x][:, 256:].ravel() for d in data])
        ref2 = np.stack([np.concatenate((d[x][:, :nc], d[z]), axis=1).ravel() for d in data])
        report["cases"][f"slice{index}"] = dict(**compare(ref1, b[y]), layers=layers)
        report["cases"][f"join{index}"] = compare(ref2, b[u])
        print(
            index, [(name, s["bitwise_mismatched_values"]) for name, s in report["cases"].items()], flush=True
        )
    report["passed"] = all(
        not c["bitwise_mismatched_values"] and not c["nonfinite_pairs"] for c in report["cases"].values()
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "candidate", "library", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = check(args)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    raise SystemExit(0 if result["passed"] else 1)
