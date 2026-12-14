"""Match the native YOLO26m TensorRT Softmax tactic against YoloSoftmax400."""

import argparse
import ctypes as ct
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tensorrt as trt
from check_narrow import compare, cuda_call

SHAPE = (1, 4, 400, 400)
SCALES = [
    1.0,
    4.0,
    0.1,
    12.0,
    2.0,
    1.0,
    0.0,
    0.001,
    0.02,
    0.2,
    0.8,
    1.0,
    3.0,
    5.0,
    6.0,
    9.0,
    15.0,
    20.0,
    45.0,
    100.0,
    256.0,
    1024.0,
]
TACTIC = "0x4c311f19c8424918"


def build(builder, runtime, timing, plugin):
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    x = net.add_input("scores", trt.float16, SHAPE)
    if plugin:
        creator = trt.get_plugin_registry().get_plugin_creator("YoloSoftmax400", "1", "")
        if creator is None:
            raise RuntimeError("Missing YoloSoftmax400 in plugin library")
        instance = creator.create_plugin("attn", trt.PluginFieldCollection([]))
        layer = net.add_plugin_v2([x], instance)
    else:
        layer = net.add_softmax(x)
        layer.axes = 8
    y = layer.get_output(0)
    y.name = "weights"
    y.dtype = trt.float16
    net.mark_output(y)
    cfg = builder.create_builder_config()
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cfg.set_flag(trt.BuilderFlag.FP16)
    cache = cfg.create_timing_cache(timing)
    if not cfg.set_timing_cache(cache, False):
        raise ValueError("Incompatible timing cache")
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("Failed to build micrograph")
    engine = runtime.deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    if len(layers) != 1 or (not plugin and layers[0]["TacticValue"] != TACTIC):
        raise ValueError(f"Unexpected layers or tactics: {layers}")
    for name in ["scores", "weights"]:
        if (
            list(engine.get_tensor_shape(name)) != list(SHAPE)
            or engine.get_tensor_dtype(name) != trt.float16
            or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
        ):
            raise ValueError(f"Unexpected shape or layout: {name}")
    return engine, layers[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    _library = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL)
    cuda = ct.CDLL("libcudart.so")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    runtime = trt.Runtime(logger)
    engines, contexts, layers = [], [], []
    for plugin in (False, True):
        engine, layer = build(builder, runtime, args.cache.read_bytes(), plugin)
        engines.append(engine)
        contexts.append(engine.create_execution_context())
        layers.append(layer)
    rng = np.random.default_rng(23)
    cases = []
    with ExitStack() as stack:
        a, b = ct.c_void_p(), ct.c_void_p()
        size = ct.c_size_t(int(np.prod(SHAPE)) * 2)
        for ptr in (a, b):
            cuda_call(cuda.cudaMalloc, ct.byref(ptr), size)
            stack.callback(cuda_call, cuda.cudaFree, ptr)
        for scale in SCALES:
            scores = (rng.standard_normal(SHAPE, dtype=np.float32) * scale).astype(np.float16)
            cuda_call(cuda.cudaMemcpy, a, ct.c_void_p(scores.ctypes.data), size, 1)
            results = []
            for eng, ctx in zip(engines, contexts):
                weights = np.empty_like(scores)
                cuda_call(cuda.cudaMemset, b, 255, size)
                bindings = {"scores": a.value, "weights": b.value}
                if not ctx.execute_v2([bindings[eng.get_tensor_name(i)] for i in range(2)]):
                    raise RuntimeError("Micrograph execution failed")
                cuda_call(cuda.cudaMemcpy, ct.c_void_p(weights.ctypes.data), b, size, 2)
                results.append(weights)
            cases.append(
                dict(scale=scale, input_sha256=hashlib.sha256(scores).hexdigest(), **compare(*results))
            )
    passed = all(not c["bitwise_mismatched_values"] and not c["nonfinite_pairs"] for c in cases)
    report = {
        "seed": 23,
        "shape": SHAPE,
        "layers": layers,
        "cases": cases,
        "passed": passed,
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
        "cache_sha256": hashlib.sha256(args.cache.read_bytes()).hexdigest(),
    }
    with args.report.open("x") as f:
        json.dump(report, f, indent=2)
    print("verified" if passed else "failed", len(cases), "cases")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
