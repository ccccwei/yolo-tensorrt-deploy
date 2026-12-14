from pathlib import Path
p=Path(__file__).parent
cases=[(64,256,32,64,32,2)]
for k in (32,64):
 for m,n in [(64,256),(128,256),(128,128),(64,128),(256,128),(128,64),(32,256),(256,64)]:
  for a,b in [(32,64),(64,32),(64,64),(32,32),(16,64),(32,128),(64,128),(128,32)]:
   if a>m or b>n:continue
   nt=(m//a)*(n//b)*32
   if not 128<=nt<=512 or m*k//8%nt or n*k//8%nt or m*n>nt*260:continue
   for s in range(2,min(192//k,98304//((m+n)*k*2),4)+1):
    c=(m,n,a,b,k,s)
    if c not in cases: cases.append(c)
print(len(cases))
(p/'cases').write_text(''.join('ENTRY(%d, %s);\n'%(i,', '.join(map(str,c))) for i,c in enumerate(cases)))
for j in [128,256]:
 source='#include "gemm.cuh"\nextern "C" int run(int split,int t,const void* a,const void* b,const void* w,void* y,cudaStream_t st){\nswitch(t){\n'
 source+='#define ENTRY(ID,...) case ID:return projection::invoke<%d,%d,__VA_ARGS__,%d>(a,w,y,st,b)\n'%(j*3//2,j*2,j)
 (p/f'baseline{j}.cu').write_text(source+'#include "cases"\n} return -1;}\n')
s=Path("tools/engine_plugins/sweep40.py").read_text().replace("for split in (512, 256):","for split in [args.split]:\n        global INPUTS,OUTPUTS,PIXELS,MODES,TIMING\n        INPUTS=split*3//2; OUTPUTS=split*2; PIXELS=25600 if split==128 else 6400\n        MODES=args.modes or range("+str(len(cases))+")\n        TIMING=SimpleNamespace(warmup=10, rounds=args.rounds, iterations=args.iterations)").replace("args = parser.parse_args()", """parser.add_argument('split',type=int)
    parser.add_argument('--modes',type=int,nargs='+')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--iterations',type=int,default=60)
    args=parser.parse_args()""").replace("best = min(medians, key=medians.get)", "best = min(medians, key=medians.get)\n        print('base',medians[0], sorted(medians.items(),key=lambda t:t[1])[:10],flush=True)")
(p/'run.py').write_text(s)
