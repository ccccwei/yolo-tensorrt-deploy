import numpy as np, onnx as o, tensorrt as trt, ctypes as ct
from pathlib import Path
d=Path(__file__).parent
import sys
plugin=ct.CDLL(str(d/sys.argv[1]))
c=ct.CDLL('libcudart.so')
logger=trt.Logger(trt.Logger.ERROR)
runtime=trt.Runtime(logger)
eng=runtime.deserialize_cuda_engine((d/'tiny16.engine').read_bytes())
ctx=eng.create_execution_context()
a=[np.empty(tuple(eng.get_binding_shape(i)),dtype=trt.nptype(eng.get_binding_dtype(i))) for i in range(4)]
ptr=[ct.c_void_p() for i in range(4)]
for i in range(4):
 assert c.cudaMalloc(ct.byref(ptr[i]),a[i].nbytes)==0
 print(i,eng.get_binding_name(i),a[i].shape,a[i].dtype)
a[0][:]=np.random.default_rng(23).standard_normal(a[0].shape,dtype=np.float32)*10.0
assert c.cudaMemcpy(ptr[0],ct.c_void_p(a[0].ctypes.data),a[0].nbytes,1)==0
assert ctx.execute_v2([v.value for v in ptr])
for i in range(4):
 if i:assert c.cudaMemcpy(ct.c_void_p(a[i].ctypes.data),ptr[i],a[i].nbytes,2)==0
 a[i].tofile(d/f'x{i}.bin')

for i,t in enumerate(a): print(i,t.min(),t.max())
a=[v.reshape(1,80,80,256).transpose(0,3,1,2) for v in a]
arrs={eng.get_binding_name(i):v for i,v in enumerate(a)}
B=arrs['fused'][0]
R=next(t[0] for k,t in arrs.items() if '/act/Mul_output' in k and 'model.23' in k)
A=next(t[0] for k,t in arrs.items() if '/conv/Conv_output' in k)
print('wrong',np.sum(B!=R), np.max(abs(B-R)))
X=np.pad(a[0][0].astype(np.float16).astype(np.float32),((0,0),(1,1),(1,1)))
W=np.load(d/'coeff.npy').astype(np.float16).astype(np.float32)
P=[X[:,k//3:k//3+80,k%3:k%3+80]*W[k,:,None,None] for k in range(9)]
for keys in [np.arange(9),np.arange(9).reshape(3,3).T.flatten(),np.arange(9)[::-1]]:
 val=sum(P[k] for k in keys)
 val=(val+W[9,:,None,None]).astype(np.float16).astype(np.float32)
 print('acc',keys,np.sum(A!=val),np.max(np.abs(A-val)))
mask=(B!=R)
print(A[mask][:12],B[mask][:12],R[mask][:12])
