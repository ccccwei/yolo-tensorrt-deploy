r"""Check FP16 convolution kernels against a single-layer TensorRT 8.6 HWC8 graph.

    PYTHONPATH=artifacts/yolo26m-sub3/pylib .venv-export/bin/python \
        tools/engine_plugins/check_projections.py 13 libtrial.so trial.json --modes 0 1 2

Each run_k{2,13,25}(x, coefficients, y, stream, mode) receives packed FP16
NHWC buffers, FP16 [R,S,O,I] followed by bias[O], and returns zero on success.
Results describe isolated contiguous tensors, not the latency of the full graph.
"""
import argparse
import ctypes as ct
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .check_narrow import build, cuda_call
else:
    from check_narrow import build, cuda_call


# Prefix, input side, input and output channels, filter side, stride.
SHAPES = {2: ("/model.1/", 320, 64, 128, 3, 2),
          13: ("/model.2/cv2/", 160, 192, 256, 1, 1),
          25: ("/model.4/cv2/", 80, 384, 512, 1, 1)}


def fp16(data, rounding):
    if data.dtype != np.float32 or not np.isfinite(data).all() or np.max(np.abs(data)) > 65504:
        raise ValueError("Expected finite coefficients within FP16 range")
    rounded = data.astype(np.float16)
    if rounding == "away":
        with np.errstate(over="ignore"):
            farther = np.nextafter(rounded, np.copysign(np.float16(np.inf), rounded))
        midpoint = (rounded.astype(np.float32) + farther.astype(np.float32)) * 0.5
        return np.where(data == midpoint, farther, rounded)
    return rounded


def extract(model, k, rounding="even", bias_rounding=None, interleave=False):
    return extract_chain(model, SHAPES[k], rounding, bias_rounding, interleave, name=f"K{k}")


def extract_chain(model, spec, rounding="even", bias_rounding=None, interleave=False, name=None):
    prefix, size, ci, co, width, stride = spec
    nodes = [n for n in model.graph.node if n.name.startswith(prefix)]
    if [(n.domain, n.op_type) for n in nodes] != [("", "Conv"), ("", "Sigmoid"), ("", "Mul")]:
        raise ValueError(f"Unexpected graph at {prefix}")
    conv, sig, mul = nodes
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    if (len(conv.input) != 3 or list(sig.input) != list(conv.output)
            or list(mul.input) != [conv.output[0], sig.output[0]]
            or attrs != dict(kernel_shape=[width]*2, strides=[stride]*2, pads=[width//2]*4,
                             dilations=[1, 1], group=1)):
        raise ValueError(f"Unexpected convolution at {prefix}")
    tensors = {t.name: t for t in model.graph.initializer}
    initializers = [tensors[x] for x in conv.input[1:]]
    weight, bias = map(numpy_helper.to_array, initializers)
    if weight.shape != (co, ci, width, width) or bias.shape != (co,):
        raise ValueError("Unexpected weight or bias dimensions")
    if interleave:
        # New channel 32q + 8r + 2s + h takes original channel 32q + 8s + 2r + h.
        order = np.arange(co).reshape(-1, 4, 4, 2).swapaxes(1, 2).ravel()
        weight, bias = weight[order], bias[order]
    coeff = np.concatenate((fp16(weight, rounding).transpose(2, 3, 0, 1).ravel(),
                            fp16(bias, bias_rounding or rounding)))
    x = helper.make_tensor_value_info(conv.input[0], TensorProto.FLOAT, [1, ci, size, size])
    y = helper.make_tensor_value_info(mul.output[0], TensorProto.FLOAT, [1, co, size//stride, size//stride])
    graph = helper.make_graph(nodes, name or prefix, [x], [y], initializers)
    tiny = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(tiny)
    return tiny, coeff


def compare(expected, actual):
    diff = expected.view(np.uint16) != actual.view(np.uint16)
    finite = np.isfinite(expected) & np.isfinite(actual)
    count = int(np.count_nonzero(diff))
    nonfinite = int(finite.size - np.count_nonzero(finite))
    item = dict(values=int(expected.size), bitwise_mismatched_values=count, nonfinite_pairs=nonfinite,
                sha256=hashlib.sha256(actual).hexdigest(), max_abs_finite=0.0)
    if count:
        idx = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
        item["first_difference"] = dict(hwc=idx, reference_bits=int(expected.view(np.uint16)[idx]),
                                        candidate_bits=int(actual.view(np.uint16)[idx]))
        mask = finite & diff
        delta = np.abs(expected[mask].astype(np.float32) - actual[mask].astype(np.float32))
        item["max_abs_finite"] = float(delta.max()) if delta.size else None
    return item


def force_reference(trt, logger, builder, runtime, tiny, expected):
    """Rebuild just this micrograph with the requested tactic, without timing-cache selection."""
    class Selector(trt.IAlgorithmSelector):
        def select_algorithms(self, context, choices):
            matches = [i for i, option in enumerate(choices)
                       if (option.algorithm_variant.tactic & ((1 << 64) - 1)) == int(expected["TacticValue"], 16)]
            # Non-convolution auxiliary decisions may have no matching tactic.
            # The Inspector still has to match exactly for a successful report.
            return matches or list(range(len(choices)))

        def report_algorithms(self, contexts, choices):
            pass

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(tiny.SerializeToString()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    for tensor in (network.get_input(0), network.get_output(0)):
        tensor.dtype = trt.float16
        tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    selector = Selector()
    config.algorithm_selector = selector
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT selector build failed")
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT selector deserialization failed")
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    return engine, layers


def time_rounds(cuda, stream, launch, start, stop, args):
    """Same last input for every timing. One pair of events per batch."""
    names = list(launch)
    result = []
    for label in names:
        for _ in range(args.warmup):
            launch[label]()
    cuda_call(cuda.cudaStreamSynchronize, stream)
    for r in range(args.rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        elapsed = {}
        for label in order:
            fn = launch[label]
            cuda_call(cuda.cudaEventRecord, start, stream)
            for _ in range(args.iterations):
                fn()
            cuda_call(cuda.cudaEventRecord, stop, stream)
            cuda_call(cuda.cudaEventSynchronize, stop)
            ms = ct.c_float()
            cuda_call(cuda.cudaEventElapsedTime, ct.byref(ms), start, stop)
            elapsed[label] = float(ms.value * 1000 / args.iterations)
        result.append(elapsed)
    return result


def execute(args, trt, engine, coeff, report):
    _, size, ci, co, _, stride = SHAPES[args.kernel]
    hwc = [(size, size, ci), (size//stride, size//stride, co)]
    if engine.num_bindings != 2:
        raise ValueError("Expected one input and one output")
    for i, (h, w, c) in enumerate(hwc):
        if (tuple(engine.get_binding_shape(i)) != (1, c, h, w) or engine.binding_is_input(i) != (i == 0)
                or engine.get_binding_dtype(i) != trt.float16 or engine.get_binding_format(i) != trt.TensorFormat.HWC8):
            raise ValueError(f"Expected FP16 HWC8 at binding {i}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Cannot create execution context")
    cuda = ct.CDLL("libcudart.so")
    library = ct.CDLL(str(args.library.resolve()))
    entry = getattr(library, f"run_k{args.kernel}")
    entry.restype = ct.c_int
    entry.argtypes = [ct.c_void_p]*4 + [ct.c_int]
    rng = np.random.default_rng(args.seed)
    with ExitStack() as stack:
        def create(fn, destroy, *params):
            ptr = ct.c_void_p()
            cuda_call(fn, ct.byref(ptr), *params)
            stack.callback(cuda_call, destroy, ptr)
            return ptr

        def upload(ptr, arr):
            cuda_call(cuda.cudaMemcpyAsync, ptr, ct.c_void_p(arr.ctypes.data), ct.c_size_t(arr.nbytes), 1, stream)
            cuda_call(cuda.cudaStreamSynchronize, stream)

        stream = create(cuda.cudaStreamCreate, cuda.cudaStreamDestroy)
        start = create(cuda.cudaEventCreate, cuda.cudaEventDestroy)
        stop = create(cuda.cudaEventCreate, cuda.cudaEventDestroy)
        x, y, w = [create(cuda.cudaMalloc, cuda.cudaFree, ct.c_size_t(n))
                   for n in (int(np.prod(hwc[0]))*2, int(np.prod(hwc[1]))*2, coeff.nbytes)]
        upload(w, coeff)
        bindings = [x.value, y.value]

        def baseline():
            if not context.execute_async_v2(bindings, stream.value):
                raise RuntimeError("TensorRT enqueue failed")

        def candidate(mode):
            code = entry(x, w, y, stream, mode)
            if code:
                raise RuntimeError(f"Mode {mode} failed with code {code}")

        def read(fn):
            buf = np.empty(hwc[1], np.float16)
            cuda_call(cuda.cudaMemsetAsync, y, 255, ct.c_size_t(buf.nbytes), stream)
            fn()
            cuda_call(cuda.cudaMemcpyAsync, ct.c_void_p(buf.ctypes.data), y, ct.c_size_t(buf.nbytes), 2, stream)
            cuda_call(cuda.cudaStreamSynchronize, stream)
            return buf

        launch = {"trt": baseline}
        launch.update({str(mode): lambda m=mode: candidate(m) for mode in args.modes})
        report["samples"] = []
        for i in range(args.samples):
            data = rng.standard_normal(hwc[0], dtype=np.float32).astype(np.float16)
            upload(x, data)
            expected = read(baseline)
            if not np.isfinite(expected).all():
                raise RuntimeError("Non-finite TensorRT output")
            rec = dict(input_sha256=hashlib.sha256(data).hexdigest(),
                       control_sha256=hashlib.sha256(expected).hexdigest(), modes={})
            for mode in args.modes:
                rec["modes"][str(mode)] = compare(expected, read(launch[str(mode)]))
            report["samples"].append(rec)
            print(f"Sample {i} bit differences:", {k: v['bitwise_mismatched_values']
                                                  for k, v in rec["modes"].items()}, flush=True)
        times = time_rounds(cuda, stream, launch, start, stop, args)
        report["round_mean_us"] = times
        report["median_us"] = {k: statistics.median(r[k] for r in times) for k in launch}
        report["bit_exact"] = {k: all(not r["modes"][k]["bitwise_mismatched_values"]
                                      for r in report["samples"]) for k in launch if k != "trt"}


def check(args):
    import tensorrt as trt

    tiny, coeff = extract(onnx.load(args.model), args.kernel, args.rounding, args.bias_rounding, args.interleave)
    conv = tiny.graph.node[0].name
    expected, = [r for r in json.loads(args.inspector.read_text())["Layers"] if r["Name"].startswith(conv+" + ")]
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    builder = trt.Builder(logger)
    if args.force_tactic:
        engine, layers = force_reference(trt, logger, builder, runtime, tiny, expected)
    else:
        engine, layers = build(trt, logger, builder, runtime, tiny, args.cache.read_bytes())
    actual, = [l for l in layers if l.get("ParameterType") == "Convolution"]
    match = (len(layers) == 1 and actual["TacticValue"] == expected["TacticValue"]
             and actual["TacticName"] == expected["TacticName"])
    print(f"K{args.kernel} TRT {actual['TacticValue']} expected {expected['TacticValue']} match={match}", flush=True)
    dims = expected["Inputs"][0]["Dimensions"]
    sources = [args.model, args.inspector, args.library]
    if not args.force_tactic:
        sources.append(args.cache)
    report = dict(kernel=args.kernel, conv=conv, tensorrt=trt.__version__, numpy=np.__version__,
                  force_tactic=args.force_tactic,
                  input_hwc=dims[2:] + [dims[1]], interleave=args.interleave,
                  expected_tactic=expected["TacticValue"], actual_tactic=actual["TacticValue"],
                  expected_name=expected["TacticName"], actual_name=actual["TacticName"],
                  layers=len(layers), tactic_match=match, seed=args.seed, modes=args.modes,
                  rounding=args.rounding, bias_rounding=args.bias_rounding or args.rounding,
                  coefficients_sha256=hashlib.sha256(coeff).hexdigest(),
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  warmup=args.warmup, iterations=args.iterations, rounds=args.rounds)
    execute(args, trt, engine, coeff, report)
    report["passed"] = match and all(report["bit_exact"].values())
    print("Median batch mean, us:", report["median_us"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernel", choices=SHAPES, type=int)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/yolo26m-roofline/narrow.onnx"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/yolo26m-sub3/selected/fast.cache"))
    parser.add_argument("--inspector", type=Path, default=Path("artifacts/yolo26m-roofline/selected/combined.layers.json"))
    parser.add_argument("--modes", type=int, nargs="+", default=[0])
    parser.add_argument("--force-tactic", action="store_true", help="Select the full graph's tactic without timing cache")
    parser.add_argument("--interleave", action="store_true", help="Transpose pairs within 32-channel output groups")
    parser.add_argument("--rounding", choices=["even", "away"], default="even")
    parser.add_argument("--bias-rounding", choices=["even", "away"])
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if (args.samples < 1 or args.iterations < 1 or args.warmup < 1 or args.rounds < 1
            or args.seed < 0 or args.output.exists() or len(args.modes) != len(set(args.modes))):
        parser.error("Need positive counts, unique modes, nonnegative seed and a new output file")
    result = check(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
