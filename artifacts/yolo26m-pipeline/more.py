from pathlib import Path
d=Path(__file__).parent
c=(d/'cases').read_text().splitlines()
c=[a for i,a in enumerate(c) if i in (0,1,3,4,6,8,9,12,13,14,15,16,18,19,20,21,22,23,24,25,26,27,35,37,38,75,117)]
for a in (64,128):
 for b in (32,64,128):
  for m,n in [(128,256),(256,128),(128,128),(64,256),(256,256)]:
   if a>m or m//a*(n//b)*32>512:continue
   for s in (2,3):
    if (m+n)*s*64>98304:continue
    c.append(f'ENTRY(0,{m},{n},{a},{b},32,{s});')
for layer,ci,split in [(11,256,0),(76,384,256)]:
 s='''#include "gemm.cuh"
extern "C" int run(int split,int t,const void* a,const void* b,const void* w,void* y,cudaStream_t st){
switch(t){
#define ENTRY(ID,...) case ID:return projection::invoke<%d,256,__VA_ARGS__,%d>(a,w,y,st,b)
'''%(ci,split)
 configs=list(dict.fromkeys(row.split(',',1)[1].replace(' ','') for row in c))
 s+='\n'.join(f'ENTRY({i},'+row for i,row in enumerate(configs))
 (d/f'more{layer}.cu').write_text(s+'\n}return -1;}\n')
 print(layer,len(configs))
 s=(d/'bench.py').read_text().replace('INPUTS=split*3//2; OUTPUTS=split*2;',f'INPUTS={ci}; OUTPUTS=256;').replace('range(165)',f'range({len(configs)})').replace('right = upload(PIXELS * (INPUTS - split))','right=upload(max(PIXELS*(INPUTS-split),128))')
 (d/f'more{layer}.py').write_text(s)
