from pathlib import Path
d=Path(__file__).parent
p=Path("tools/engine_plugins")
s=(p/'projections/gemm.cuh').read_text()
s=s.replace('const int r0 = blockIdx.x * BM, c0 = blockIdx.y * BN;', '''constexpr bool pad40 = I == 768 && 1600 % BM != 0;
    const int r0 = blockIdx.x * BM, c0 = blockIdx.y * BN;''')
s=s.replace('''            if (step * K < Split)
                input<BM, K, nt, Split>(a, x, step);''','''            if constexpr (pad40) {
#pragma unroll
                for (int j = 0; j < BM * (K/8) / nt; ++j) {
                    int id = j * nt + threadIdx.x, row = id / (K/8), col = id % (K/8);
                    int valid = r0 + row < 1600 ? row : 0;
                    const auto *ptr = step*K < Split ? x + valid*(Split/8) + step*(K/8) :
                         other + valid*((I-Split)/8) + (step-Split/K)*(K/8);
                    cp(a + offset<K>(row,col),ptr + col);
                }
            } else if (step * K < Split)
                input<BM, K, nt, Split>(a, x, step);''')
s=s.replace('!paddedNeck || pixel < 1600', '!(paddedNeck || pad40) || pixel < 1600')
s=s.replace('sites % BM == 0 || (I == 1024 && O == 512)', 'sites % BM == 0 || I == 768 || (I == 1024 && O == 512)')
(d/'padded.cuh').write_text(s)
cases=[(64,256,64,32,32,2)]
for m,n in [(128,256),(64,512),(128,128),(256,128),(128,512),(256,256),(64,256)]:
 for a,b in [(32,64),(64,32),(64,64),(64,128),(128,64),(32,128),(128,32)]:
  nt=m//a*(n//b)*32
  if a>m or nt<128 or nt>512 or m*4%nt or n*4%nt:continue
  for stages in (2,3,4):
   if (m+n)*64*stages>98304:continue
   v=(m,n,a,b,32,stages)
   if v not in cases:cases.append(v)
print(len(cases))
for split in (512,256):
 s='''#include "padded.cuh"
extern "C" int run(int split,int t,const void* a,const void* b,const void* w,void* y,cudaStream_t st){
 switch(t){
#define ENTRY(ID,...) case ID:return projection::invoke<768,512,__VA_ARGS__,%d>(a,w,y,st,b)
'''%split
 s+='\n'.join('ENTRY(%d, %s);'%(i,', '.join(map(str,c))) for i,c in enumerate(cases))
 (d/f'pad{split}.cu').write_text(s+'\n}return -1;}\n')
s=(d/'bench.py').read_text().replace('INPUTS=split*3//2; OUTPUTS=split*2; PIXELS=25600 if split==128 else 6400','INPUTS=768; OUTPUTS=512; PIXELS=1600').replace('range(165)',f'range({len(cases)})')
(d/'padtest.py').write_text(s)
