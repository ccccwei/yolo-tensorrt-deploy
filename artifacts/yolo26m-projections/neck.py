from pathlib import Path
s=Path("gemm.cuh").read_text()
s=s.replace('template<int I,int O,int BM,int BN,int WM,int WN,int K,int S,int Split=0,bool Dual=false>\n__global__','''// A 40x40 site maps to four distinct outputs in the 80x80 skip tensor.
// Rows in each warp are ordered by subpixel, then by low-resolution site.
__device__ __forceinline__ int expanded(int row) {
    const int src=(row/64)*16+row%16;
    const int sub=(row/16)%4;
    return (src/40*2+sub/2)*80+src%40*2+sub%2;
}

template<int I,int O,int BM,int BN,int WM,int WN,int K,int S,int Split=0,bool Dual=false>
__global__''')
s=s.replace('    if constexpr(Dual)x+=r0*16+8;', '''    constexpr bool neck=I==1024;
    static_assert(!neck || (WM==64 && Split==512));
    if constexpr(neck)x+=r0/4*64;
    else if constexpr(Dual)x+=r0*16+8;''')
s=s.replace('if constexpr(Split)other+=','if constexpr(Split && !neck)other+=')
s=s.replace('        if constexpr(Dual)input', '''        if constexpr(neck){
            if(step*K<512){
                #pragma unroll
                for(int j=0;j<(BM/4*(K/8)+nt-1)/nt;++j){
                    int i=j*nt+threadIdx.x;
                    if(i<BM/4*(K/8)){
                        int row=i/(K/8),col=i%(K/8);
                        cp(a+offset<K>(row,col),x+row*64+step*(K/8)+col);
                    }
                }
            } else {
                #pragma unroll
                for(int j=0;j<BM*(K/8)/nt;++j){
                    int i=j*nt+threadIdx.x;
                    int row=i/(K/8),col=i%(K/8);
                    cp(a+offset<K>(row,col),other+expanded(r0+row)*64+(step-512/K)*(K/8)+col);
                }
            }
        } else if constexpr(Dual)input''')
s=s.replace('        const U src=sm+(s%S)*bytes;', '''        const U src=sm+(s%S)*bytes;
        // The original reduction processes the upsampled half FIRST.
        // Preserve that half-precision accumulator verbatim at the boundary.
        if(neck && s*K==512) {
            #pragma unroll
            for(int m=1;m<M;++m){
                #pragma unroll
                for(int n=0;n<N*2;++n){
                    acc[m][n][0]=acc[0][n][0];
                    acc[m][n][1]=acc[0][n][1];
                }
            }
        }
        const bool coarse=neck && s*K<512;''')
s=s.replace('for(int m=0;m<M;m++)a[m]=load(src+offset<K>(wm+m*16+lane%16,2*k+lane/16));','''for(int m=0;m<M;m++)if(!coarse || !m)
                a[m]=load(src+offset<K>((coarse?wm/4:wm+m*16)+lane%16,2*k+lane/16));''')
s=s.replace('for(int m=0;m<M;m++){','for(int m=0;m<M;m++)if(!coarse || !m){')
s=s.replace('const int row=r0+wm+r*8+lane/4;','const int pixel=r0+wm+r*8+lane/4;\n            const int row=neck ? expanded(pixel) : pixel;')
s=s.replace('I==384?6400:25600','I>=384?6400:25600')
Path('neck.cuh').write_text(s)
s=Path('inner.cu').read_text().replace('#include "gemm.cuh"','#include "neck.cuh"')
s=s.replace('{32,160,32,64*64+64,64,1}', '{32,160,32,64*64+64,64,1},\n    {512,40,512,1024*256+256,256,1}')
s=s.replace('v.side/v.stride','(v.first==512 ? 80 : v.side/v.stride)').replace('v.second,v.side','v.second,(v.first==512 ? 80 : v.side)')
s=s.replace('            if (v.stride==2)', '''            if (v.first==512) return projection::invoke<1024,256,128,128,64,64,32,3,512>(x,w,y,stream,input[2]);
            if (v.stride==2)''')
Path('neck.cu').write_text(s)
