import numpy as np, onnx as o, tensorrt as trt, ctypes as ct
from pathlib import Path
d=Path(__file__).parent
c=ct.CDLL('libcudart.so')
logger=trt.Logger(trt.Logger.ERROR)
runtime=trt.Runtime(logger)
eng=runtime.deserialize_cuda_engine((d/'stem16.engine').read_bytes())
ctx=eng.create_execution_context()
a=[np.empty(tuple(eng.get_binding_shape(i)),dtype=trt.nptype(eng.get_binding_dtype(i))) for i in range(4)]
ptr=[ct.c_void_p() for i in range(4)]
for i in range(4):
 assert c.cudaMalloc(ct.byref(ptr[i]),a[i].nbytes)==0
 print(i,eng.get_binding_name(i),a[i].shape,a[i].dtype)
a[0][:]=np.random.default_rng(23).random(a[0].shape,dtype=np.float32)
a[0].fill(0)
rng=np.random.default_rng(679)
for i in range(27):
 for j in range(27):
  for rep in range(16):
   p=(i*27+j)*16+rep
   y,x=4*(p//158)+2,4*(p%158)+2
   for t in [i,j]:
    a[0][0,t%3,y+t//9-1,x+(t//3)%3-1]=rng.uniform(-4,4)
assert c.cudaMemcpy(ptr[0],ct.c_void_p(a[0].ctypes.data),a[0].nbytes,1)==0
assert ctx.execute_v2([v.value for v in ptr])
for i in range(4):
 if i:assert c.cudaMemcpy(ct.c_void_p(a[i].ctypes.data),ptr[i],a[i].nbytes,2)==0
 a[i].tofile(d/f'sparse{i}.bin')
g=o.load(d/'stemcheck.onnx').graph
w={v.name:o.numpy_helper.to_array(v) for v in g.initializer}
W=w[g.node[0].input[1]]
wpack=np.zeros((64,64),np.float16)
wpack[:,:36].reshape(64,9,4)[:,:,:3]=W.transpose(0,2,3,1).reshape(64,9,3)
wpack.tofile(d/'w.bin')
w[g.node[0].input[2]].astype(np.float16).tofile(d/'b.bin')
