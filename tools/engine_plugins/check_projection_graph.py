r"""Compare complete projection subgraphs against plugin nodes with FP16 HWC8 boundaries.

    PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python \
        tools/engine_plugins/check_projection_graph.py SRC.onnx DST.onnx LIB.so OUT.json

Graph outputs are bound and compared by name, including both YoloDual outputs.
A different reference tactic is reported independently of raw output equality.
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

if __package__:
    from .check_narrow import cuda_call
    from .check_projections import compare
    from .fuse_projections import contracts
    from .plugin_shapes import DOMAIN
else:
    from check_narrow import cuda_call
    from check_projections import compare
    from fuse_projections import contracts
    from plugin_shapes import DOMAIN


# Plugin node, source prefixes in output order, additional upstream operators.
CASES = {
    "up40": (
        "/model.13/cv1/Projection",
        ["/model.13/cv1/"],
        ["/model.11/Constant", "/model.11/Resize", "/model.12/Concat"],
    ),
    "entry4": ("/model.4/cv1/Projection", ["/model.4/cv1/"], []),
    "join19": ("/model.19/cv1/Projection", ["/model.19/cv1/"], ["/model.18/Concat"]),
    "neck": (
        "/model.16/cv1/Projection",
        ["/model.16/cv1/"],
        ["/model.14/Constant", "/model.14/Resize", "/model.15/Concat"],
    ),
    "dual16": ("/model.16/m.0/Dual", ["/model.16/m.0/cv1/", "/model.16/m.0/cv2/"], []),
    "inner16": ("/model.16/m.0/cv3/Projection", ["/model.16/m.0/cv3/"], ["/model.16/m.0/Concat"]),
    "exit16": ("/model.16/cv2/Projection", ["/model.16/cv2/"], ["/model.16/Concat"]),
    "front": ("/model.2/cv1/Projection", ["/model.2/cv1/"], []),
    "dual": ("/model.2/m.0/Dual", ["/model.2/m.0/cv1/", "/model.2/m.0/cv2/"], []),
    "inner": ("/model.2/m.0/cv3/Projection", ["/model.2/m.0/cv3/"], ["/model.2/m.0/Concat"]),
    "split13": ("/model.2/cv2/Projection", ["/model.2/cv2/"], ["/model.2/Concat"]),
    "k2": ("/model.1/Projection", ["/model.1/"], []),
    "k25": ("/model.4/cv2/Projection", ["/model.4/cv2/"], []),
}

for index in (0, 1):
    root = f"/model.23/one2one_cv3.0/one2one_cv3.0.{index}/one2one_cv3.0.{index}.1/"
    CASES[f"head{index}"] = (root + "Projection", [root], [])

for index in (4, 6, 13, 19):
    prefix = f"/model.{index}/"
    root = prefix + "m.0/"
    CASES[f"dual{index}"] = (root + "Dual", [root + "cv1/", root + "cv2/"], [])
    CASES[f"inner{index}"] = (root + "cv3/Projection", [root + "cv3/"], [root + "Concat"])
    CASES[f"exit{index}"] = (prefix + "cv2/Projection", [prefix + "cv2/"], [prefix + "Concat"])


def extract(src, dst, shapes, case):
    node_name, prefixes, extra = CASES[case]
    selected = set(extra) | {
        p + suffix for p in prefixes for suffix in ("conv/Conv", "act/Sigmoid", "act/Mul")
    }
    nodes = [n for n in src.graph.node if n.name in selected]
    if len(nodes) != len(selected):
        raise ValueError(f"Missing original nodes at {case}")
    (plugin,) = [n for n in dst.graph.node if n.name == node_name]
    if plugin.domain != DOMAIN or plugin.op_type != ("YoloDual" if len(prefixes) == 2 else "YoloProjection"):
        raise ValueError(f"Unexpected plugin at {case}")
    outputs = [next(n for n in nodes if n.name == p + "act/Mul").output[0] for p in prefixes]
    if list(plugin.output) != outputs:
        raise ValueError(f"Unexpected output order at {case}")
    inputs = [plugin.input[0], *plugin.input[2:]]
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"Duplicate input tensor at {case}")
    if case in ("head0", "head1"):
        # The previous depthwise plugin has no ONNX schema. Both ends of
        # this 1x1 convolution are bound to the verified 80x80 HWC8 shape.
        (producer,) = [n for n in src.graph.node if inputs[0] in n.output]
        if producer.domain != DOMAIN or producer.op_type != "YoloDwSilu":
            raise ValueError(f"Unexpected upstream operator in {case}")
        shapes = {name: (TensorProto.FLOAT, [1, 256, 80, 80]) for name in inputs + outputs}
    dimensions = {}
    for name in inputs + outputs:
        dtype, dims = shapes[name]
        if dtype != TensorProto.FLOAT or len(dims) != 4 or dims[0] != 1 or dims[1] % 8 or min(dims) < 1:
            raise ValueError(f"Expected static NCHW with channels divisible by eight at {name}")
        dimensions[name] = dims

    def graph(model, ops):
        names = {x for n in ops for x in n.input if x}
        weights = [w for w in model.graph.initializer if w.name in names]
        external = names - {w.name for w in weights} - {y for n in ops for y in n.output}
        if set(inputs) != external:
            raise ValueError(f"Different graph inputs at {case}: {external} vs {inputs}")

        def info(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, dimensions[name])

        g = helper.make_graph(ops, case, list(map(info, inputs)), list(map(info, outputs)), weights)
        tiny = helper.make_model(g, opset_imports=model.opset_import, ir_version=model.ir_version)
        onnx.checker.check_model(tiny)
        return tiny

    return graph(src, nodes), graph(dst, [plugin]), inputs, outputs, dimensions


def build(trt, logger, builder, runtime, tiny, timing, force=None):
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(tiny.SerializeToString()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for getter, count in [(net.get_input, net.num_inputs), (net.get_output, net.num_outputs)]:
        for i in range(count):
            tensor = getter(i)
            tensor.dtype = trt.float16
            tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    if force:

        class Selector(trt.IAlgorithmSelector):
            def select_algorithms(self, context, choices):
                ids = [
                    i
                    for i, a in enumerate(choices)
                    if a.algorithm_variant.tactic & ((1 << 64) - 1) == int(force, 16)
                ]
                return ids or list(range(len(choices)))

            def report_algorithms(self, contexts, choices):
                pass

        selector = Selector()
        cfg.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
        cfg.algorithm_selector = selector
    else:
        cache = cfg.create_timing_cache(timing)
        if cache is None or not cfg.set_timing_cache(cache, False):
            raise RuntimeError("Timing cache rejected")
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TRT micrograph build failed")
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TRT micrograph deserialization failed")
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    return engine, layers


def runner(stack, cuda, trt, engine, inputs, outputs, dimensions):
    ctx = engine.create_execution_context()
    if ctx is None:
        raise RuntimeError("Could not create execution context")
    bindings = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
    if sorted(bindings) != sorted(inputs + outputs):
        raise ValueError(f"Unexpected bindings: {bindings}")
    pointers, host = {}, {}
    for i, name in enumerate(bindings):
        if (
            list(engine.get_binding_shape(i)) != dimensions[name]
            or engine.binding_is_input(i) != (name in inputs)
            or engine.get_binding_dtype(i) != trt.float16
            or engine.get_binding_format(i) != trt.TensorFormat.HWC8
        ):
            raise ValueError(f"Expected FP16 HWC8 at {name}")
        _, c, h, w = dimensions[name]
        ptr = ct.c_void_p()
        cuda_call(cuda.cudaMalloc, ct.byref(ptr), ct.c_size_t(c * h * w * 2))
        stack.callback(cuda_call, cuda.cudaFree, ptr)
        pointers[name] = ptr
        if name in outputs:
            host[name] = np.empty((h, w, c), np.float16)

    def run(data):
        for name, value in data.items():
            cuda_call(
                cuda.cudaMemcpy, pointers[name], ct.c_void_p(value.ctypes.data), ct.c_size_t(value.nbytes), 1
            )
        for name, buf in host.items():
            cuda_call(cuda.cudaMemset, pointers[name], 255, ct.c_size_t(buf.nbytes))
        if not ctx.execute_v2([pointers[name].value for name in bindings]):
            raise RuntimeError("TRT execution failed")
        for name, buf in host.items():
            cuda_call(
                cuda.cudaMemcpy, ct.c_void_p(buf.ctypes.data), pointers[name], ct.c_size_t(buf.nbytes), 2
            )
        return host

    return run


def descriptor(layer):
    return {key: layer.get(key) for key in ("Name", "LayerType", "TacticName", "TacticValue", "PluginType")}


def check(args):
    import tensorrt as trt

    src, dst = onnx.load(args.source), onnx.load(args.candidate)
    shapes = contracts(src)
    original = json.loads(args.inspector.read_text())["Layers"]
    timing = args.cache.read_bytes()
    cuda = ct.CDLL("libcudart.so")
    logger = trt.Logger(trt.Logger.ERROR)
    _library = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL)
    runtime = trt.Runtime(logger)
    builder = trt.Builder(logger)
    report = {
        "seed": args.seed,
        "samples": args.samples,
        "tensorrt": trt.__version__,
        "numpy": np.__version__,
        "distribution": "standard normal in FP32 cast to FP16, RNG reset per case",
        "sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.source, args.candidate, args.library, args.inspector, args.cache)
        },
        "cases": {},
    }
    for case in args.cases:
        control, trial, inputs, outputs, dims = extract(src, dst, shapes, case)
        (expected,) = [r for r in original if r["Name"].startswith(CASES[case][1][0] + "conv/Conv ")]
        force = expected["TacticValue"] if args.force_tactic else None
        before, layers = build(trt, logger, builder, runtime, control, timing, force)
        after, plugins = build(trt, logger, builder, runtime, trial, timing)
        if not any(l.get("PluginType") == trial.graph.node[0].op_type for l in plugins):
            raise ValueError(f"{case}: plugin missing from prepared engine")
        conv = [r for r in layers if r.get("ParameterType") == "Convolution"]
        match = (
            len(conv) == 1
            and conv[0]["TacticValue"] == expected["TacticValue"]
            and conv[0]["TacticName"] == expected["TacticName"]
        )
        result = {
            "inputs": inputs,
            "outputs": outputs,
            "dimensions": dims,
            "tactic_match": match,
            "forced": bool(force),
            "expected": descriptor(expected),
            "control_layers": list(map(descriptor, layers)),
            "candidate_layers": list(map(descriptor, plugins)),
            "samples": [],
            "values": 0,
            "bitwise_mismatched_values": 0,
            "nonfinite_pairs": 0,
        }
        rng = np.random.default_rng(args.seed)
        with ExitStack() as stack:
            ref = runner(stack, cuda, trt, before, inputs, outputs, dims)
            new = runner(stack, cuda, trt, after, inputs, outputs, dims)
            for i in range(args.samples):
                data = {}
                for name in inputs:
                    _, c, h, w = dims[name]
                    data[name] = rng.standard_normal((h, w, c), dtype=np.float32).astype(np.float16)
                x, y = ref(data), new(data)
                rec = {
                    "input_sha256": {n: hashlib.sha256(buf).hexdigest() for n, buf in data.items()},
                    "outputs": {},
                }
                for name in outputs:
                    stats = compare(x[name], y[name])
                    stats["control_sha256"] = hashlib.sha256(x[name]).hexdigest()
                    stats["candidate_sha256"] = stats.pop("sha256")
                    rec["outputs"][name] = stats
                    for key in ("values", "bitwise_mismatched_values", "nonfinite_pairs"):
                        result[key] += stats[key]
                result["samples"].append(rec)
            del ref, new
        del before, after
        result["passed"] = not result["bitwise_mismatched_values"] and not result["nonfinite_pairs"]
        report["cases"][case] = result
        print(
            case,
            "TRT",
            [r["TacticValue"] for r in conv],
            "expected",
            force or expected["TacticValue"],
            "tactic_match",
            match,
            "differences",
            result["bitwise_mismatched_values"],
            "/",
            result["values"],
            flush=True,
        )
    report["all_tactics_match"] = all(x["tactic_match"] for x in report["cases"].values())
    report["passed"] = all(x["passed"] for x in report["cases"].values())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("source", "candidate", "library", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--cases", nargs="+", choices=CASES, default=["neck", "front", "dual", "inner", "split13"])
    p.add_argument(
        "--force-tactic", action="store_true", help="Prefer original convolution ID instead of cache"
    )
    p.add_argument("--cache", type=Path, default=Path("artifacts/yolo26m-sub3/selected/fast.cache"))
    p.add_argument(
        "--inspector", type=Path, default=Path("artifacts/yolo26m-roofline/selected/combined.layers.json")
    )
    args = p.parse_args()
    if args.samples < 1 or args.seed < 0 or args.output.exists() or len(set(args.cases)) != len(args.cases):
        p.error("Expected positive count, nonnegative seed, unique cases and a new output")
    result = check(args)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
