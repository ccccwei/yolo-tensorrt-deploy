from pathlib import Path
d=Path(__file__).parent
s=(d/"gemm.cuh").read_text()
s=s.replace("namespace projection", "namespace network").replace("constexpr bool neck = I == 1024;","constexpr bool neck = I == 1024;\n    constexpr bool pad = neck && O==512 && (1600%BM!=0);")
s=s.replace("cp(a + offset<K>(row, col), x + row * 64 + step * (K / 8) + col);","""const int inRow = (pad && r0 / 4 + row >= 400) ? 0 : row;
                        cp(a + offset<K>(row, col), x + inRow * 64 + step * (K / 8) + col);""")
s=s.replace("other + expanded<O == 512 ? 20 : 40>(r0 + row) * 64","other + expanded<O == 512 ? 20 : 40>((pad && r0+row>=1600) ? 0 : r0+row) * 64")
s=s.replace("} else\n                y[row * (O / 8)","} else if (!pad || pixel < 1600)\n                y[row * (O / 8)")
s=s.replace("static_assert(sites % BM == 0);","static_assert((sites % BM == 0) || (I==1024 && O==512));")
s=s.replace("dim3(sites / BM,", "dim3((sites+BM-1) / BM,")
(d/"pad.cuh").write_text(s)
s=(d/"sweep.cu").read_text().replace('#include "gemm.cuh"','#include "gemm.cuh"\n#include "pad.cuh"')
s=s[:s.index('    V(0,')] + '''    V(0,64,128,32,32,3);
    V(1,64,128,32,32,2);
    V(6,64,256,32,32,2);
    }
#undef V
#define V(id,bm,bn,wn,k,stages) case id: return network::invoke<1024,O,bm,bn,64,wn,k,stages,512>(x,w,y,s,skip)
    switch(mode) {
'''+s[s.index('    V(18,'):]
s=s[:s.index('extern "C"')]+'''extern "C" int run(int index,int mode,const void *x,const void *skip,const void *w,void *y,cudaStream_t s){
    return test<512>(mode,x,skip,w,y,s);
}
'''
(d/'pad.cu').write_text(s)
