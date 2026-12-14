import numpy as np, onnx as o, tensorrt as trt, ctypes as ct
from pathlib import Path
d=Path(__file__).parent
import sys
plugin=ct.CDLL(str(d/sys.argv[1]))
c=ct.CDLL('libcudart.so')
logger=trt.Logger(trt.Logger.ERROR)
runtime=trt.Runtime(logger)
eng=runtime.deserialize_cuda_engine((d/'six.engine').read_bytes())
ctx=eng.create_execution_context()
a=[np.empty(tuple(eng.get_binding_shape(i)),dtype=trt.nptype(eng.get_binding_dtype(i))) for i in range(24)]
ptr=[ct.c_void_p() for i in range(24)]
for i in range(24):
 assert c.cudaMalloc(ct.byref(ptr[i]),a[i].nbytes)==0


for i in range(6):
 a[i][:]=np.random.default_rng(23).standard_normal(a[i].shape,dtype=np.float32)
 assert c.cudaMemcpy(ptr[i],ct.c_void_p(a[i].ctypes.data),a[i].nbytes,1)==0
assert ctx.execute_v2([v.value for v in ptr])
for i in range(6,24):
 assert c.cudaMemcpy(ct.c_void_p(a[i].ctypes.data),ptr[i],a[i].nbytes,2)==0
a=[v.reshape(-1,v.shape[1]) for v in a]
for i in range(6):
 A,R,B=a[6+i*3:9+i*3]
 print(i,'wrong',np.sum(R!=B), np.max(abs(R-B)))
 mask=(B!=R)
 print(A[mask][:5],B[mask][:5],R[mask][:5])
 C=A.shape[1]
 H=80>>(i//2)
 W=np.load(d/f'coeff{i//2}{i%2}.npy').astype(np.float16).astype(np.float32)
 X=np.pad(a[i].reshape(H,H,C).astype(np.float32),((1,1),(1,1),(0,0)))
 P=[X[k//3:k//3+H,k%3:k%3+H]*W[k] for k in range(9)]
 val=(sum(P)+W[9]).astype(np.float16).reshape(-1,C)
 print('acc',np.sum(A!=val),np.max(np.abs(A-val)))
 if i==4:
  print(np.unique(np.where(A!=val)[1],return_counts=True))
  np.save(d/"a4.npy",A)
  np.save(d/"x4.npy",X)
  np.save(d/"r4.npy",R)
