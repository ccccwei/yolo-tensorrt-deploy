from pathlib import Path
import numpy as np
d=Path(__file__).parent
u=np.load(d/"pe.npz")
x=np.pad(u['x'].astype(np.float32),((1,1),(1,1),(0,0)))
w,skip,y=u['w'].astype(np.float32),u['skip'].astype(np.float32),u['y']
h=lambda r:r.astype(np.float16).astype(np.float32)
for order in [list(range(9)), [0,3,6,1,4,7,2,5,8]]:
 for pre in [0,1]:
  for f in [False,True]:
   a=w[-1] if pre else 0
   for i in order:
    a=x[i//3:i//3+20,i%3:i%3+20]*w[i]+a
    if f:a=h(a)
   if not pre:a=a+w[-1]
   print(order[:3],pre,f,(h(a+skip)!=y).sum(),(h(h(a)+skip)!=y).sum())
for pre in [0,1]:
 a=skip if pre else 0
 for i in range(9):
  a=h(x[i//3:i//3+20,i%3:i%3+20]*w[i]+a)
 y1=h(h(a+skip)+w[-1]);y2=h(h(w[-1]+skip)+a)
 print('shuffle',pre,(y1!=y).sum(),(y2!=y).sum(),(h(a+w[-1])!=y).sum(),(h(a+w[-1]+skip)!=y).sum())
 if not pre:print('first samples',[(y.ravel()[i],y1.ravel()[i],y2.ravel()[i],a.ravel()[i],skip.ravel()[i],w[-1][i]) for i in range(8)])
a=0
for i in range(9):a=h(x[i//3:i//3+20,i%3:i%3+20].astype(np.float64)*w[i]+a)
print('double exact',(h(h(a+skip)+w[-1])!=y).sum())
