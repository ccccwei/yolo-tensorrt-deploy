"""Compare fused model.2 to the previous two separate HWC8 kernels."""
import ctypes as ct
from pathlib import Path
from contextlib import ExitStack
import argparse
import json
import statistics
import hashlib
import numpy as np
import onnx
from onnx import numpy_helper
from check_projections import time_rounds
from check_narrow import cuda_call

p=argparse.ArgumentParser()
p.add_argument("graph",type=Path)
p.add_argument("lib",type=Path)
p.add_argument("out",type=Path)
p.add_argument("--modes",type=int,nargs="+",default=list(range(18)))
p.add_argument("--samples",type=int,default=2)
p.add_argument("--warmup",type=int,default=40)
p.add_argument("--rounds",type=int,default=7)
p.add_argument("--iterations",type=int,default=250)
args=p.parse_args()
rng=np.random.default_rng(23)
m=onnx.load(args.graph)
coef={t.name:numpy_helper.to_array(t).astype(np.float16) for t in m.graph.initializer if t.name.startswith("/model.2/")}
w1=coef["/model.2/cv1/projection_coefficients"]
w2=coef["/model.2/m.0/Dual/projection_coefficients"]
cuda=ct.CDLL("libcudart.so")
lib=ct.CDLL(str(args.lib.resolve()))
entry=lib.run
entry.argtypes=[ct.c_int]+[ct.c_void_p]*7
entry.restype=ct.c_int
with ExitStack() as stack:
    def create(fn, destroy, *params):
        ptr=ct.c_void_p()
        cuda_call(fn,ct.byref(ptr),*params)
        stack.callback(cuda_call,destroy,ptr)
        return ptr
    stream=create(cuda.cudaStreamCreate,cuda.cudaStreamDestroy)
    start=create(cuda.cudaEventCreate,cuda.cudaEventDestroy)
    stop=create(cuda.cudaEventCreate,cuda.cudaEventDestroy)
    x,w,v,y,a,b=[create(cuda.cudaMalloc,cuda.cudaFree,ct.c_size_t(n*2)) for n in [25600*128,w1.size,w2.size,25600*128,25600*32,25600*32]]
    for ptr,t in zip((w,v),(w1,w2)):
        cuda_call(cuda.cudaMemcpy,ptr,ct.c_void_p(t.ctypes.data),ct.c_size_t(t.nbytes),1)
    def run(mode):
        ret=entry(mode,x,w,v,y,a,b,stream)
        if ret:raise RuntimeError(f"{mode} failed with {ret}")
    def read(mode):
        output=[np.empty((25600,c),np.float16) for c in [128,32,32]]
        for ptr,t in zip((y,a,b),output):
            cuda_call(cuda.cudaMemsetAsync,ptr,255,ct.c_size_t(t.nbytes),stream)
        run(mode)
        for ptr,t in zip((y,a,b),output):
            cuda_call(cuda.cudaMemcpyAsync,ct.c_void_p(t.ctypes.data),ptr,ct.c_size_t(t.nbytes),2,stream)
        cuda_call(cuda.cudaStreamSynchronize,stream)
        return output
    stats=dict(samples=[],seed=23,reference="prior K3+K4",iterations=args.iterations,warmup=args.warmup,
               sha256={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in [args.graph,args.lib]})
    for i in range(args.samples):
        data=rng.standard_normal((25600,128),dtype=np.float32).astype(np.float16)
        cuda_call(cuda.cudaMemcpy,x,ct.c_void_p(data.ctypes.data),ct.c_size_t(data.nbytes),1)
        ctrl=read(-1)
        assert all(np.isfinite(t).all() for t in ctrl)
        result=dict(input=hashlib.sha256(data).hexdigest(),outputs=[hashlib.sha256(t).hexdigest() for t in ctrl],differences={})
        for mode in args.modes:
            result['differences'][mode]=[int((a1.view(np.uint16)!=b1.view(np.uint16)).sum()) for a1,b1 in zip(ctrl,read(mode))]
        print(i,result['differences'],flush=True)
        stats["samples"].append(result)
    launch={str(m):lambda j=m:run(j) for m in [-1]+args.modes}
    rounds=time_rounds(cuda,stream,launch,start,stop,args)
    stats['batch_mean_us']=rounds
    stats['median_us']={k:statistics.median(z[k] for z in rounds) for k in launch}
    stats['passed']=all(not any(v) for sample in stats['samples'] for v in sample['differences'].values())
    print(stats['median_us'])
    args.out.write_text(json.dumps(stats,indent=2)+'\n')
