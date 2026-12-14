#include <cuda_runtime.h>
#include <cuda_fp16.h>
namespace attention_grid {
// The residual is linear [256,400], the spatial branch and output use HWC8.
// Preserve the FP16 FMA sequence, then add the residual and lastly the bias.
template<int C>
__global__ void positional(const half2* __restrict__ x, const half2* __restrict__ coeff,
                           const half2* __restrict__ skip, half2* __restrict__ y) {
    __shared__ half2 trans[C][8+1];
    const int tx = threadIdx.x;
    const int x0 = blockIdx.x*4, y0=blockIdx.y*4, c0=blockIdx.z*C;
    // One lane per channel and 4 adjacent spatial sites.
    const int sc=tx/2, sh=(tx%2)*2;
    #pragma unroll
    for (int h=0;h<2;h++) {
        const int ix = (c0+sc)*200+(y0+sh+h)*10+x0/2;
        uint2 pair=reinterpret_cast<const uint2*>(skip)[ix/2];
        *reinterpret_cast<unsigned*>(&trans[sc][(sh+h)*2])=pair.x;
        *reinterpret_cast<unsigned*>(&trans[sc][(sh+h)*2+1])=pair.y;
    }
    const int c = tx%(C/2), t = tx/(C/2);
    const int py=y0+t/2*2, px=x0+t%2*2;
    const int ch=c0/2+c;
    half2 values[4][4];
    #pragma unroll
    for(int h=0;h<4;h++){
        #pragma unroll
        for(int w=0;w<4;w++){
           const int iy=py+h-1, ix=px+w-1;
           values[h][w]=unsigned(iy)<20 && unsigned(ix)<20 ? x[(iy*20+ix)*128+ch]:__float2half2_rn(0);
        }
    }
    half2 sums[2][2]={};
    #pragma unroll
    for(int k=0;k<9;k++){
        half2 weight=coeff[k*128+ch];
        #pragma unroll
        for(int h=0;h<2;h++){
            #pragma unroll
            for(int w=0;w<2;w++) sums[h][w]=__hfma2(values[h+k/3][w+k%3],weight,sums[h][w]);
        }
    }
    const half2 bias=coeff[9*128+ch];
    __syncthreads();
    #pragma unroll
    for(int h=0;h<2;h++){
        const int i=(t/2*2+h)*2+t%2;
        half2 a=trans[2*c][i], b=trans[2*c+1][i];
        const int pos=((py+h)*20+px)*128+ch;
        y[pos]=__hadd2(__hadd2(sums[h][0],__lows2half2(a,b)),bias);
        y[pos+128]=__hadd2(__hadd2(sums[h][1],__highs2half2(a,b)),bias);
    }
}
}
