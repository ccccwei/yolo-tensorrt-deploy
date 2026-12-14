from pathlib import Path
p=Path('tools/engine_plugins')
d=Path(__file__).parent
s=(p/'fuse_narrow.py').read_text()
s=s[:s.index("if __package__")]+'''DOMAIN = "yolo.deploy"


def coefficients(weight, bias):
    """Pack FP16 filters as [tap, input half, output tile, lane, scalar], then bias."""
    if (weight.shape != (64, 64, 3, 3) or bias.shape != (64,)
            or weight.dtype != np.float32 or bias.dtype != np.float32):
        raise ValueError("Expected FP32 weights [64,64,3,3] and bias [64]")
    block, tile, lane, q = np.indices((2, 8, 32, 8))
    oc = tile * 8 + lane // 4
    ic = block * 32 + (q // 2) * 8 + (lane % 4) * 2 + q % 2
    order = np.arange(64).reshape(-1, 4, 4, 2).swapaxes(1, 2).ravel()
    filters = weight[order].reshape(64, 64, 9).transpose(2, 0, 1)
    packed = np.concatenate((filters[:, oc, ic].ravel(), bias[order]))
'''+s[s.index("    if not np.isfinite"):]
s=s.replace("the four 32-channel model.2","eight 64-channel model.4/model.16").replace("YoloNarrow","YoloMid").replace('"Narrow"','"Mid"').replace('    shapes = infer_shapes(model)\n    feature = (TensorProto.FLOAT, [1, 32, 160, 160])\n','').replace('or shapes.get(n.output[0]) != feature or','or')
i=s.index('    current = find')
j=s.index('    seq =')
piece=s[s.index('    for block'):j].replace('"/model.2/', '"/model.{layer}/')
s=s[:i]+'''    for layer in (4, 16):
        current = f"/model.{layer}/m.0/cv1/act/Mul_output_0"
        producer, = [n for n in graph.node if current in n.output]
        if producer.op_type not in ("Mul", "YoloDual"):
            raise ValueError(f"Unknown input producer at {layer}")
'''+''.join('    '+t if t.strip() else t for t in piece.splitlines(keepends=True))+s[j:]
(d/'fuse_mid.py').write_text(s)
s=(p/'check_narrow.py').read_text()
s=s.replace('K6-K9','K15–18 and K83–86').replace("32, 160, 160","64, 80, 80").replace("160, 160, 32","80, 80, 64").replace('kernel - 6','kernel - (15 if kernel < 80 else 83)').replace('/model.2/', '/model.{4 if kernel < 80 else 16}/').replace('YoloNarrow','YoloMid').replace('("optimized.onnx", "fast.layers.json", "fast.cache")','("ptail.onnx", "engines/ptail.layers.json", "engines/ptail.cache")').replace('range(6, 10)','(*range(15, 19), *range(83, 87))')
s='''"""Compare eight 64-channel 3x3 convolutions on FP16 HWC8 buffers against TensorRT."""\n'''+s[s.index('import argparse'):]
(d/'check_mid.py').write_text(s)
s=(p/'check_projections.py').read_text()
s='''import check_mid
from check_mid import *
from check_projections import *
from fuse_mid import coefficients
''' + s[s.index('def execute'):s.index('def check(')]
s=s.replace('    _, size, ci, co, _, stride = SHAPES[args.kernel]', '    size, ci, co, stride = 80, 64, 64, 1').replace('    if engine.num_bindings != 2:', '    if engine.num_bindings not in (2,3):').replace('        raise ValueError("Expected one input and one output")','        raise ValueError()\n    if engine.num_bindings==3: hwc.append(hwc[0])').replace('!= (i == 0)','!= (i < engine.num_bindings - 1)').replace('getattr(library, f"run_k{args.kernel}")','library.runmid').replace('[ct.c_void_p]*4','[ct.c_void_p]*5').replace('        bindings = [x.value, y.value]', '''        skip=create(cuda.cudaMalloc, cuda.cudaFree, ct.c_size_t(819200)) if engine.num_bindings==3 else None
        bindings=[x.value,skip.value,y.value] if skip else [x.value,y.value]''').replace('entry(x, w, y, stream, mode)','entry(x,w,skip,y,stream,mode)').replace('            upload(x, data)', '            upload(x, data)\n            if skip: upload(skip,rng.standard_normal(hwc[0], dtype=np.float32).astype(np.float16))')
s+="""
import sys
import tensorrt as trt
from types import SimpleNamespace
d=Path(__file__).parent
p=Path('artifacts/yolo26m-projections')
src=onnx.load(p/'ptail.onnx')
layers=json.load((p/'engines/ptail.layers.json').open())['Layers']
for kernel in [15,16]:
    tiny,_,_=check_mid.extract(src,kernel,False)
    name=tiny.graph.node[0].name
    expected,=[r for r in layers if r["Name"].startswith(name+" + ")]
    tensors={w.name:numpy_helper.to_array(w) for w in tiny.graph.initializer}
    packed=coefficients(*(tensors[t] for t in tiny.graph.node[0].input[1:]))
    coeff=fp16(packed,'away')
    logger=trt.Logger(trt.Logger.ERROR)
    runtime=trt.Runtime(logger)
    builder=trt.Builder(logger)
    engine,info=build(trt,logger,builder,runtime,tiny,(p/'engines/ptail.cache').read_bytes())
    actual,=[l for l in info if l.get('ParameterType')=='Convolution']
    print(actual['TacticValue'], expected['TacticValue'],flush=True)
    args=SimpleNamespace(kernel=kernel,seed=23,library=d/(sys.argv[1]+'.so'),modes=list(range(int(sys.argv[2]))),samples=2,rounds=7,warmup=30,iterations=350)
    rec=dict(kernel=kernel,actual=actual['TacticValue'],expected=expected['TacticValue'])
    execute(args,trt,engine,coeff,rec)
    print('median',rec['median_us'],flush=True)
    (d/(sys.argv[1]+str(kernel)+'.json')).write_text(json.dumps(rec,indent=2))
    del engine,builder,runtime
"""
(d/'bench.py').write_text(s)
