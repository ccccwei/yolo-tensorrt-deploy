from pathlib import Path
p=Path(__file__).parent
for h in [64,128]:
 s='''#include "combined.cuh"
extern "C" int run(int t,const void* x,const void* a,const void* b,const void* wi,const void* w,void* temp,void*y,cudaStream_t st){
 if(!t) {
    int r=projection::invoke<%s>(a,wi,temp,st,b);
    if(r)return r;
    return projection::invoke<%s>(x,w,y,st,temp);
 }
 switch(t){
'''% (('64,64,128,64,32,32,32,2,32','192,256,64,256,32,64,32,2,128') if h==64 else ('128,128,64,128,32,32,32,3,64','384,512,64,256,32,64,32,2,256'))
 i=1
 for m,n in [(64,256),(128,256),(128,128),(64,128),(32,256),(64,512)]:
  if n>4*h:continue
  for a,b in [(32,64),(64,32),(64,64),(32,128),(64,128)]:
   nt=m//a*(n//b)*32
   if nt<128 or nt>512 or m*n>nt*230:continue
   for stages in (2,3,4):
    if (m+n)*64*(stages-1)+max((m+h)*h*2,(m+n)*64+m*h*2)>99328:continue
    for d in (32,64):
     dm=m*h*32//nt//d
     if dm%16 or dm<16 or dm>m or dm>64:continue
     s+=f' case {i}:return funnel::launch<{h},{m},{n},{a},{b},{stages},{d}>(x,a,b,wi,w,y,st);\n'
     i+=1
 (p/f'comb{h}.cu').write_text(s+'}return -1;}\n')
 print(h,i)
