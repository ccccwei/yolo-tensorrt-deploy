import check_wide
from check_wide import *
from check_projections import *
from fuse_packed import coefficients
def execute(args, trt, engine, coeff, report):
    size, ci, co, stride = 40, 128, 128, 1
    hwc = [(size, size, ci), (size//stride, size//stride, co)]
    if engine.num_bindings not in (2,3):
        raise ValueError()
    if engine.num_bindings==3: hwc.append(hwc[0])
    for i, (h, w, c) in enumerate(hwc):
        if (tuple(engine.get_binding_shape(i)) != (1, c, h, w) or engine.binding_is_input(i) != (i < engine.num_bindings - 1)
                or engine.get_binding_dtype(i) != trt.float16 or engine.get_binding_format(i) != trt.TensorFormat.HWC8):
            raise ValueError(f"Expected FP16 HWC8 at binding {i}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Cannot create execution context")
    cuda = ct.CDLL("libcudart.so")
    library = ct.CDLL(str(args.library.resolve()))
    import subprocess
    for line in subprocess.check_output(["nm","-D",str(args.library.resolve())],text=True).splitlines():
        if 'midILb' in line and 'Li3EEEvPK5uint4' in line:
            cuda_call(cuda.cudaFuncSetAttribute, getattr(library,line.split()[-1]),8,24576)
    entry = library.runwide
    entry.restype = ct.c_int
    entry.argtypes = [ct.c_void_p]*5 + [ct.c_int]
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
        skip=create(cuda.cudaMalloc, cuda.cudaFree, ct.c_size_t(409600)) if engine.num_bindings==3 else None
        bindings=[x.value,skip.value,y.value] if skip else [x.value,y.value]

        def baseline():
            if not context.execute_async_v2(bindings, stream.value):
                raise RuntimeError("TensorRT enqueue failed")

        def candidate(mode):
            code = entry(x,w,skip,y,stream,mode)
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
            if skip: upload(skip,rng.standard_normal(hwc[0], dtype=np.float32).astype(np.float16))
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



import sys
import tensorrt as trt
from types import SimpleNamespace
d=Path(__file__).parent
p=Path('artifacts/yolo26m-fusion/selected')
src=onnx.load(p/'optimized.onnx')
layers=json.load((p/'optimized.layers.json').open())['Layers']
for kernel in [22,23]:
    tiny,_,_=check_wide.extract(src,kernel,False)
    name=tiny.graph.node[0].name
    expected,=[r for r in layers if r["Name"].startswith(name+" + ")]
    tensors={w.name:numpy_helper.to_array(w) for w in tiny.graph.initializer}
    packed=coefficients(*(tensors[t] for t in tiny.graph.node[0].input[1:]))
    coeff=fp16(packed,'away')
    logger=trt.Logger(trt.Logger.ERROR)
    runtime=trt.Runtime(logger)
    builder=trt.Builder(logger)
    engine,info=build(trt,logger,builder,runtime,tiny,(p/'optimized.cache').read_bytes())
    actual,=[l for l in info if l.get('ParameterType')=='Convolution']
    print(actual['TacticValue'], expected['TacticValue'],flush=True)
    args=SimpleNamespace(kernel=kernel,seed=23,library=d/(sys.argv[1]+'.so'),modes=list(range(int(sys.argv[2]))),samples=2,rounds=7,warmup=30,iterations=350)
    rec=dict(kernel=kernel,actual=actual['TacticValue'],expected=expected['TacticValue'])
    execute(args,trt,engine,coeff,rec)
    print('median',rec['median_us'],flush=True)
    (d/(sys.argv[1]+str(kernel)+'.json')).write_text(json.dumps(rec,indent=2))
    del engine,builder,runtime
