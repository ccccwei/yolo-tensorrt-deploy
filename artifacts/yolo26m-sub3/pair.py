import numpy as np
from pathlib import Path
d=Path(__file__).parent
x=np.fromfile(d/'sparse0.bin',np.float32).reshape(3,640,640)
ref=np.fromfile(d/'sparse1.bin',np.float16).reshape(64,320,320)
b=np.fromfile(d/'b.bin',np.float16)
w=np.fromfile(d/'w.bin',np.float16).reshape(64,16,4)[:,:9,:3].reshape(64,27).T
p=np.arange(27*27*16).reshape(27,27,16)
y,u=(p//158)*4+2,(p%158)*4+2
t=np.arange(27)[:,None,None]
def val(t):return x[t%3,y+t//9-1,u+(t//3)%3-1].astype(np.float16).astype(np.float32)[...,None]*w[t].astype(np.float32)
A=val(t);B=val(t.transpose(1,0,2))
B[np.arange(27),np.arange(27)]=0
R=ref[:,y//2,u//2].transpose(1,2,3,0)
res=np.stack([((s.astype(np.float16)+b)!=R).sum((2,3)) for s in [A+B,A.astype(np.float16)+B,A+B.astype(np.float16),A.astype(np.float16)+B.astype(np.float16)]])
print('diag', res[0].diagonal())
print('min',res.min(0).mean(),res.min(0).max())
for row in res.argmin(0):print(''.join('=<>X'[i] for i in row))
