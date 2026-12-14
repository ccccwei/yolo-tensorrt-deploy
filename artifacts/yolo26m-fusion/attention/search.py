import numpy as np,itertools
from pathlib import Path
d=Path(__file__).parent
u,v=[np.fromfile(d/(label+'0'),np.float16).reshape(1600,-1) for label in ('in','out')]
print(u[0,:6],v[0,:6],v.sum(1,dtype=np.float32)[:20])
u=u.astype(np.float32)
def h(x):return x.astype(np.float16).astype(np.float32)
def rank(u):
 res=[]
 for shift,exp,den,inv in itertools.product([False,True],repeat=4):
  s=u-u.max(1,keepdims=True)
  e=np.exp(h(s) if shift else s)
  x=h(e) if exp else e
  t=x.sum(1,keepdims=True)
  if den:t=h(t)
  for j,a in enumerate([e,h(e)]):
   q=h(a*h(1/t) if inv else a/t)
   res.append((np.sum(q!=v),shift,exp,den,inv,j))
 print(sorted(res)[:12])
rank(u)
