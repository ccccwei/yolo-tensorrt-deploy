r"""Compare K6-K9 or the eight --mid convolutions independently on random FP16 HWC8 buffers with TensorRT 8.6.

Example from the repository root (set PYTHONPATH to the TensorRT Python package):

    PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python tools/engine_plugins/check_narrow.py \
        artifacts/yolo26m-sub3/selected artifacts/yolo26m-roofline/narrow.onnx \
        artifacts/yolo26m-roofline/libnarrow1.so narrow-check.json --samples 4 --seed 23

The selected directory supplies optimized.onnx, fast.cache and fast.layers.json.
For --mid, the reference directory supplies ptail.onnx, engines/ptail.layers.json
and engines/ptail.cache for model.4 and model.16. The timing cache is read only.
Plans and input/output buffers stay in memory.
"""

import argparse
import ctypes as ct
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

SHAPE = (1, 32, 160, 160)
MID_SHAPE = (1, 64, 80, 80)


def extract(model, kernel, plugin, mid=False):
    if mid:
        layer, first = (4, 15) if kernel < 80 else (16, 83)
    else:
        layer, first = 2, 6
    shape = MID_SHAPE if mid else SHAPE
    block, residual = divmod(kernel - first, 2)
    root = f"/model.{layer}/m.0/m/m.{block}/"
    prefix = root + f"cv{residual + 1}/"
    nodes = [
        n
        for n in model.graph.node
        if n.name.startswith(prefix) or (residual and not plugin and n.name == root + "Add")
    ]
    kinds = ["Conv", "Sigmoid", "Mul"] + (["Add"] if residual else [])
    expected = [("yolo.deploy", "YoloMid" if mid else "YoloNarrow")] if plugin else [("", op) for op in kinds]
    if [(n.domain, n.op_type) for n in nodes] != expected:
        raise ValueError(f"K{kernel}: unexpected operators at {prefix}")
    names = {name for node in nodes for name in node.input}
    weights = [w for w in model.graph.initializer if w.name in names]
    inputs = [nodes[0].input[0]]
    if residual:
        inputs.append(nodes[0].input[2] if plugin else nodes[-1].input[0])
    output = nodes[-1].output[0]

    def value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(nodes, f"K{kernel}", [value(x) for x in inputs], [value(output)], weights)
    tiny = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(tiny)
    return tiny, inputs, output


def build(trt, logger, builder, runtime, tiny, timing):
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(tiny.SerializeToString()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    for tensor in [network.get_input(i) for i in range(network.num_inputs)] + [network.get_output(0)]:
        tensor.dtype = trt.float16
        tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    cache = config.create_timing_cache(timing)
    if cache is None or not config.set_timing_cache(cache, False):
        raise RuntimeError("Cannot apply reference timing cache")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT deserialization failed")
    inspector = engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    return engine, info["Layers"]


def cuda_call(func, *args):
    code = func(*args)
    if code:
        raise RuntimeError(f"{func.__name__} returned CUDA error {code}")


def run(cuda, trt, engine, inputs, output, seed, count, shape=SHAPE):
    """Bind by name, and release every successful allocation even on exceptions."""
    hwc = (shape[2], shape[3], shape[1])
    bindings = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
    if sorted(bindings) != sorted(inputs + [output]):
        raise ValueError(f"Unexpected TensorRT bindings: {bindings}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Cannot create execution context")
    rng = np.random.default_rng(seed)
    with ExitStack() as stack:
        pointers = {}
        size = int(np.prod(hwc)) * np.dtype(np.float16).itemsize
        for i, name in enumerate(bindings):
            if (
                tuple(engine.get_binding_shape(i)) != shape
                or engine.binding_is_input(i) != (name in inputs)
                or engine.get_binding_dtype(i) != trt.float16
                or engine.get_binding_format(i) != trt.TensorFormat.HWC8
            ):
                raise ValueError(f"Expected FP16 HWC8 {shape} at {name}")
            ptr = ct.c_void_p()
            cuda_call(cuda.cudaMalloc, ct.byref(ptr), ct.c_size_t(size))
            stack.callback(cuda_call, cuda.cudaFree, ptr)
            pointers[name] = ptr
        outputs = np.empty((count, *hwc), np.float16)
        for result in outputs:
            for name in inputs:
                buf = rng.normal(0, 1, hwc).astype(np.float16)
                cuda_call(cuda.cudaMemcpy, pointers[name], ct.c_void_p(buf.ctypes.data), ct.c_size_t(size), 1)
            # Poison stale output so missing writes cannot accidentally pass.
            cuda_call(cuda.cudaMemset, pointers[output], 255, ct.c_size_t(size))
            if not context.execute_v2([pointers[name].value for name in bindings]):
                raise RuntimeError("TensorRT execute_v2 failed")
            cuda_call(
                cuda.cudaMemcpy, ct.c_void_p(result.ctypes.data), pointers[output], ct.c_size_t(size), 2
            )
    return outputs


def compare(before, after):
    different = before.view(np.uint16) != after.view(np.uint16)
    valid = np.isfinite(before) & np.isfinite(after)
    delta = np.abs(before[valid].astype(np.float32) - after[valid].astype(np.float32))
    return {
        "values": before.size,
        "bitwise_mismatched_values": int(different.sum()),
        "mismatches_per_sample": [int(x.sum()) for x in different],
        "nonfinite_pairs": int((~valid).sum()),
        "max_abs_finite": float(delta.max()) if delta.size else None,
        "mean_abs_finite": float(delta.mean(dtype=np.float64)) if delta.size else None,
        "control_sha256": hashlib.sha256(before).hexdigest(),
        "candidate_sha256": hashlib.sha256(after).hexdigest(),
    }


def check(args):
    import tensorrt as trt

    if args.mid:
        files = ("ptail.onnx", "engines/ptail.layers.json", "engines/ptail.cache")
        kernels, shape, kind = (*range(15, 19), *range(83, 87)), MID_SHAPE, "YoloMid"
    else:
        files = ("optimized.onnx", "fast.layers.json", "fast.cache")
        kernels, shape, kind = range(6, 10), SHAPE, "YoloNarrow"
    paths = [args.selected / name for name in files]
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
    for kernel in kernels:
        reference, inputs, output = extract(base, kernel, False, args.mid)
        trial, ins, out = extract(candidate, kernel, True, args.mid)
        if ins != inputs or out != output:
            raise ValueError(f"K{kernel}: reference and plugin graph boundaries differ")
        conv = reference.graph.node[0].name
        (expected,) = [l for l in original if l["Name"].startswith(conv + " + ")]
        control, layers = build(trt, logger, builder, runtime, reference, timing)
        (actual,) = [l for l in layers if l.get("ParameterType") == "Convolution"]
        before = run(cuda, trt, control, inputs, output, args.seed, args.samples, shape)
        test, plugins = build(trt, logger, builder, runtime, trial, timing)
        if len([l for l in plugins if l.get("PluginType") == kind]) != 1:
            raise ValueError(f"K{kernel}: missing {kind} plugin")
        after = run(cuda, trt, test, inputs, output, args.seed, args.samples, shape)
        stats = compare(before, after)
        stats.update(
            kernel=kernel,
            conv=conv,
            inputs=inputs,
            output=output,
            expected_tactic=expected["TacticValue"],
            actual_tactic=actual["TacticValue"],
            tactic_match=expected["TacticValue"] == actual["TacticValue"],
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
    parser.add_argument("--mid", action="store_true", help="Check the eight 80x80x64 YoloMid kernels")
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
