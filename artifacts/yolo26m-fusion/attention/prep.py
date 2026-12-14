import numpy as np
sums=[];floor=[];ceil=[];counts=[]
for j in range(6):
 e=np.fromfile('exp%d'%j,np.float32).reshape(1600,400)
 v=np.fromfile('out%d'%j,np.float16).reshape(1600,400)
 d=e.sum(1,dtype=np.float64)
 q=e.astype(np.float16).astype(np.float32)
 idx=np.arange(1600)
 def pred(delta):
  inv=((1/d).astype(np.float32).view(np.int32)+np.int32(delta)).view(np.float32)
  return (q*inv[:,None]).astype(np.float16)
 lo,hi=pred(-16),pred(16)
 valid=np.all((lo<=v)&(v<=hi),axis=1);mask=(lo!=hi).any(1)
 print(j,'unstable',mask.sum(),'impossible',(~valid).sum(), 'default',np.sum(pred(0)!=v),flush=True)
 sums.append(e[mask]);floor.append(q[mask]);ceil.append(v[mask]);counts.append(d[mask])
e=np.vstack(sums);q=np.vstack(floor);v=np.vstack(ceil);d=np.concatenate(counts)
bas=(1/d).astype(np.float32).view(np.int32);lo=bas-16;hi=bas+16
for i in range(6):
 m=(lo+hi)//2
 a=(q*m.view(np.float32)[:,None]).astype(np.float16)
 inc=(a<v).any(1)
 lo=np.where(inc,m+1,lo);hi=np.where(inc,hi,m)
mininv=lo
lo=bas-16;hi=bas+16
for i in range(6):
 m=(lo+hi+1)//2
 a=(q*m.view(np.float32)[:,None]).astype(np.float16);inc=(a>v).any(1)
 lo=np.where(inc,lo,m);hi=np.where(inc,m-1,hi)
maxinv=hi
idx=np.argsort(np.minimum(maxinv-bas,bas-mininv))
print('impossible',(maxinv<mininv).sum(),e.shape)
with open('data','wb') as f:
 for i in idx:
  f.write(mininv[i].tobytes()+maxinv[i].tobytes()+e[i].tobytes())
