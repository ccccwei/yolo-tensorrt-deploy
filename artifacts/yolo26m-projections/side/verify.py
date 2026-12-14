from collections import Counter
def slot(x,c): return 4*x+(c^((x>>1)&3))
visited=set()
samples=0
for y0 in range(0,160,8):
 for x0 in range(0,160,16):
  tile={}
  for tx in range(128):
   c=tx%4
   sx=tx%64//4+1
   for j in range(5):
    sy=tx//64+2*j
    tile[sy*72+slot(sx,c)]=(x0+sx-1,y0+sy-1,c)
   if tx<80:
    sx=(tx//4%2)*17
    sy=tx//8
    tile[sy*72+slot(sx,c)]=(x0+sx-1,y0+sy-1,c)
  assert set(tile)==set(range(720))
  for warp in range(4):
   wx=warp%2*8;wy=warp//2*4
   stage={}
   for lane in range(32):
    for tap in range(9):
     for k in range(2):
      for m in range(2):
       x=wx+lane%8+tap%3; y=wy+m*2+tap//3+lane//8%2
       c=k*2+lane//16
       assert tile[y*72+slot(x,c)]==(x0+x-1,y0+y-1,c)
       samples+=1
    for r in range(4):
     c=lane%4; x=x0+wx+lane//4; y=y0+wy+r
     assert (x,y,c) not in visited
     visited.add((x,y,c))
     for j in range(4):
      stage[(r*32+slot(lane//4,c))*4+j]=(x,y,c*4+j)
   assert set(stage)==set(range(512))
   for r in range(4):
    for n in range(4):
     banks=[]
     for lane in range(32):
      p=(r*32+slot(lane//4,n))*4+lane%4
      assert stage[p]==(x0+wx+lane//4,y0+wy+r,n*4+lane%4)
      banks.append(p%32)
     assert len(set(banks))==32
    for group in range(4):
     assert len({slot(l//4,l%4)%8 for l in range(group*8,(group+1)*8)})==8
assert len(visited)==160*160*4
print('checked',samples,'LDSM row addresses', len(visited),'vectors and all output slots')
