import json, ctypes as ct
import numpy as np
import tensorrt as trt
from pathlib import Path
from check_narrow import cuda_call
cuda=ct.CDLL("libcudart.so")
dst=Path(__file__).parent
logger=trt.Logger(trt.Logger.ERROR)
builder=trt.Builder(logger)
runtime=trt.Runtime(logger)
net=builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
x=net.add_input("scores",trt.float16,(1,4,400,400))
s=net.add_softmax(x)
s.axes=8
y=s.get_output(0)
y.name="weights"
y.dtype=trt.float16
net.mark_output(y)
cfg=builder.create_builder_config()
cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
cfg.set_flag(trt.BuilderFlag.FP16)
cache=cfg.create_timing_cache(Path('artifacts/yolo26m-projections/engines/ptail.cache').read_bytes())
assert cfg.set_timing_cache(cache,False)
plan=builder.build_serialized_network(net,cfg)
engine=runtime.deserialize_cuda_engine(plan)
inspector=engine.create_engine_inspector()
data=json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
print(data)
assert data["Layers"][0]["TacticValue"]=='0x4c311f19c8424918'
(dst/"micro.json").write_text(json.dumps(data,indent=2))
context=engine.create_execution_context()
a,b=ct.c_void_p(),ct.c_void_p()
for p in (a,b):cuda_call(cuda.cudaMalloc,ct.byref(p),ct.c_size_t(1280000))
rng=np.random.default_rng(23)
for i,scale in enumerate([1.,4.,.1,12.,2.,1.] + [0.,0.001,0.02,0.2,0.8,1.,3.,5.,6.,9.,15.,20.,45.,100.,256.,1024.]):
 u=(rng.standard_normal((1600,400),dtype=np.float32)*scale).astype(np.float16)
 v=np.empty_like(u)
 cuda_call(cuda.cudaMemcpy,a,ct.c_void_p(u.ctypes.data),ct.c_size_t(u.nbytes),1)
 assert context.execute_v2([a.value,b.value])
 cuda_call(cuda.cudaMemcpy,ct.c_void_p(v.ctypes.data),b,ct.c_size_t(v.nbytes),2)
 x=u.astype(np.float32);e=np.exp(x-x.max(1,keepdims=True))
 print(i)
 u.tofile(dst/f"in{i}")
 v.tofile(dst/f"out{i}")
for p in (a,b):cuda_call(cuda.cudaFree,p)
