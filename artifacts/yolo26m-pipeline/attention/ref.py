from check_projection_graph import build
from check_narrow import cuda_call
from pathlib import Path
from onnx import helper, TensorProto, numpy_helper
import onnx, tensorrt as trt
import numpy as np,ctypes as ct, json
from fuse_dw_silu import coefficients
base=Path('artifacts/yolo26m-fusion/selected')
dst=Path(__file__).parent
s=onnx.load(base/'optimized.onnx')
logger=trt.Logger(trt.Logger.ERROR);builder=trt.Builder(logger);runtime=trt.Runtime(logger)
p='/model.10/m/m.0/attn/'
conv,add=[next(n for n in s.graph.node if n.name==p+suffix) for suffix in ['pe/conv/Conv','Add']]
inputs=[conv.input[0],add.input[0]]
output=add.output[0]
weights=[next(w for w in s.graph.initializer if w.name==name) for name in conv.input[1:]]
info=lambda n: helper.make_tensor_value_info(n,TensorProto.FLOAT,[1,256,20,20])
g=helper.make_graph([conv,add],"pe",[info(n) for n in inputs],[info(output)],weights)
tiny=helper.make_model(g,opset_imports=s.opset_import,ir_version=s.ir_version)
engine,layers=build(trt,logger,builder,runtime,tiny,(base/'optimized.cache').read_bytes())
print([(t['Name'],t['TacticValue']) for t in layers],flush=True)
(dst/'pe.json').write_text(json.dumps(layers,indent=2))
cuda=ct.CDLL('libcudart.so')
ctx=engine.create_execution_context()
raw=[ct.c_void_p() for _ in range(3)]
for p in raw: cuda_call(cuda.cudaMalloc,ct.byref(p),ct.c_size_t(204800))
rng=np.random.default_rng(23)
data={n:rng.standard_normal((20,20,256),dtype=np.float32).astype(np.float16) for n in inputs}
bindings=[engine.get_binding_name(i) for i in range(3)]
for n,v in data.items():cuda_call(cuda.cudaMemcpy,raw[bindings.index(n)],ct.c_void_p(v.ctypes.data),ct.c_size_t(204800),1)
assert ctx.execute_v2([p.value for p in raw])
y=np.empty((20,20,256),np.float16)
cuda_call(cuda.cudaMemcpy,ct.c_void_p(y.ctypes.data),raw[bindings.index(output)],ct.c_size_t(204800),2)
for ptr in raw: cuda_call(cuda.cudaFree,ptr)
x,skip=data.values()
coef=coefficients(*map(numpy_helper.to_array,weights)).astype(np.float16)
np.savez(dst/'pe.npz',x=x,skip=skip,y=y,w=coef)
