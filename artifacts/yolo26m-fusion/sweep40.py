from check_narrow import cuda_call
from check_projections import time_rounds
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
import numpy as np
import ctypes as ct
import json,statistics
d=Path(__file__).parent
lib=ct.CDLL(str(d.resolve()/'sweep40.so'))
cuda=ct.CDLL("libcudart.so")
rng=np.random.default_rng(23)
for split in (512,256):
 with ExitStack() as stack:
  def alloc(make,destroy,*args):
   q=ct.c_void_p()
   cuda_call(make,ct.byref(q),*args)
   stack.callback(cuda_call,destroy,q)
   return q
  st=alloc(cuda.cudaStreamCreate,cuda.cudaStreamDestroy)
  start,stop=[alloc(cuda.cudaEventCreate,cuda.cudaEventDestroy) for t in range(2)]
  def new(n): return alloc(cuda.cudaMalloc,cuda.cudaFree,ct.c_size_t(n*2))
  def data(n):
   a=(rng.standard_normal(n,dtype=np.float32)*.1).astype(np.float16)
   x=new(n)
   cuda_call(cuda.cudaMemcpy,x,ct.c_void_p(a.ctypes.data),ct.c_size_t(a.nbytes),1)
   return x
  a,b,w,y=data(split*1600),data((768-split)*1600),data(769*512),new(1600*512)
  def run(i):
   status=lib.run(split,i,a,b,w,y,st)
   if status:raise RuntimeError(status)
  def take(i):
   x=np.empty((1600,512),np.float16)
   cuda_call(cuda.cudaMemset,y,255,ct.c_size_t(x.nbytes))
   run(i)
   cuda_call(cuda.cudaMemcpy,ct.c_void_p(x.ctypes.data),y,ct.c_size_t(x.nbytes),2)
   assert np.isfinite(x).all()
   return x.view(np.uint16)
  expected=take(0)
  launch={}
  for i in range(18):
   assert np.array_equal(take(i),expected),i
   launch[i]=lambda i=i:run(i)
  stats=time_rounds(cuda,st,launch,start,stop,SimpleNamespace(warmup=40,rounds=7,iterations=200))
  v={i:round(statistics.median(t[i] for t in stats),3) for i in launch}
  print(split,v,min(v,key=v.get),flush=True)
  (d/f'join-{split}.json').write_text(json.dumps(dict(median_us=v,rounds=stats),indent=2))
