#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <new>
#include <string>

// Experimental, fixed to the twelve 40x40x128 convolutions in YOLO26m.
namespace yolo_wide {
using namespace nvinfer1;
constexpr char kPlugin[] = "YoloWide";
constexpr char kVersion[] = "1";

__device__ __forceinline__ half2 pairValue(unsigned bits) {
    half2 v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}
// The two original TensorRT tactics round at different boundaries.
// Conv+SiLU rounds the biased value to half. Conv+SiLU+Add keeps the
// bias sum in float and performs the residual addition in the final FMA.
template<bool Residual>
__device__ __forceinline__ half activate(half v, half bias, half extra) {
    const float x = Residual ? __half2float(v) + __half2float(bias) : __half2float(__hadd(v, bias));
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    const float gate = fmaf(0.5f, t, 0.5f);
    return __float2half_rn(Residual ? fmaf(x, gate, __half2float(extra)) : x * gate);
}

__device__ __forceinline__ int slotOf(int x, int c) { return x * 16 + (c ^ (x & 7)); }

__device__ __forceinline__ void copy16(uint4 *dst, const uint4 *src, bool valid) {
    const unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}

template<bool Residual,int X,int Y,int M,int N,int Order>
__global__ void mid(const uint4 *__restrict__ x, const uint4 *__restrict__ w,
                   const uint4 *skip, uint4 *y) {
    // Warp covers an 8 x (M / 8) rectangle, outputting N channels.
    static_assert(X%8==0 && 40%X==0 && 40%Y==0 && Y%(M/8)==0 && 128%N==0);
    constexpr int NT=X*Y/M*(128/N)*32;
    constexpr int pitch=(X+2)*16;
    __shared__ uint4 tile[(Y+2)*pitch];
    const int tx=threadIdx.x, warp=tx/32, lane=tx%32;
    const int x0=blockIdx.x*X, y0=blockIdx.y*Y;
    const int wx=0;
    const int wi=Order%4==2?(warp%2+warp/8*2):Order%4==1?warp%(64/M):warp/(128/N);
    const int wy=wi*(M/8);
    const int wn=(Order%4==2?(warp/2)%4:Order%4==1?warp/(64/M):warp%(128/N))*N;
    const int row=lane/4, col=lane%4;
    const int base=((y0+wy)*40+x0+wx+row)*16+(wn/32)*4+col;
    #pragma unroll
    for(int i=0;i<X*16*(Y+2);i+=NT) {
        int t=i+tx, sx=t/16%X, sy=t/(X*16), c=t%16;
        if(t<X*16*(Y+2)) {
            int iy=y0+sy-1;
            bool valid=unsigned(iy)<40;
            copy16(tile+sy*pitch+slotOf(sx+1,c),x+(valid?((iy*40+x0+sx)*16+c):0),valid);
        }
    }
    #pragma unroll
    for(int i=0;i<(Y+2)*32;i+=NT) {
        int t=i+tx;
        if(t<(Y+2)*32){
            int sx=(t/16%2)*(X+1), sy=t/32, c=t%16;
            int ix=x0+sx-1, iy=y0+sy-1;
            bool valid=unsigned(ix)<40 && unsigned(iy)<40;
            copy16(tile+sy*pitch+slotOf(sx,c),x+(valid?((iy*40+ix)*16+c):0),valid);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    unsigned acc[M/16][N/8][2]={};
    constexpr int Stages=0;
    extern __shared__ uint4 ring[];
    auto fetch = [&](int step){
        #pragma unroll
        for(int j=0; j<512; j+=NT) {
            int t=tx+j;
            if(t<512)copy16(ring+(step%(Stages?Stages:1))*512+t,w+(step%9*4+step/9)*512+t,true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr(Stages>0) {
        #pragma unroll
        for(int i=0;i<Stages-1;++i)fetch(i);
    } else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    constexpr int U=Order>=4?9:36;
    #pragma unroll U
    for(int step=0;step<36;++step) {
        int tap=step%9, block=step/9;
        if constexpr(Stages>0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
            __syncthreads();
            if(step+Stages-1<36)fetch(step+Stages-1);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        }
        uint4 b[N/8];
        #pragma unroll
        for(int n=0;n<N/8;++n) {
            if constexpr(Stages>0)b[n]=ring[(step%Stages)*512+(wn/8+n)*32+lane];
            else b[n]=w[(((tap*4+block)*16+wn/8+n)*32)+lane];
        }
        #pragma unroll
        for(int k=0;k<2;++k) {
            #pragma unroll
            for(int m=0;m<M/16;++m){
                const int p=(wy+m*2+tap/3+(lane/8)%2)*pitch+slotOf(wx+lane%8+tap%3,block*4+k*2+lane/16);
                const auto addr=unsigned(__cvta_generic_to_shared(tile+p));
                unsigned a[4];
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr):"memory");
                #pragma unroll
                for(int n=0;n<N/8;++n){
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(acc[m][n][0]), "+r"(acc[m][n][1])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(k ? b[n].z : b[n].x),
                          "r"(k ? b[n].w : b[n].y));
                }
            }
        }
    }
    const auto* bias=reinterpret_cast<const half2*>(w+18432);
    if constexpr (N==16) {
        #pragma unroll
        for(int r=0;r<M/8;r++){
            auto idx=(base+r*640)*2+(wn/16)%2;
            uint2 extra=Residual?reinterpret_cast<const uint2*>(skip)[idx]:make_uint2(0,0);
            unsigned out[2];
            #pragma unroll
            for(int q=0;q<2;++q){
                half2 v=pairValue(acc[r/2][q][r%2]), shift=bias[wn/2+q*4+col];
                half2 add=pairValue(q?extra.y:extra.x);
                half2 val=__halves2half2(activate<Residual>(v.x,shift.x,add.x),activate<Residual>(v.y,shift.y,add.y));
                memcpy(out+q,&val,4);
            }
            reinterpret_cast<uint2*>(y)[idx]=make_uint2(out[0],out[1]);
        }
    }
    #pragma unroll
    for(int n=0;n<N/32;n++){
        #pragma unroll
        for(int r=0;r<M/8;++r){
            auto idx=base+r*640+n*4;
            uint4 extra=Residual?skip[idx]:make_uint4(0,0,0,0);
            uint4 out;
            #pragma unroll
            for(int q=0;q<4;q++){
                half2 v=pairValue(acc[r/2][n*4+q][r%2]), shift=bias[wn/2+n*16+q*4+col];
                half2 add=pairValue(reinterpret_cast<unsigned*>(&extra)[q]);
                half2 val=__halves2half2(activate<Residual>(v.x,shift.x,add.x),activate<Residual>(v.y,shift.y,add.y));
                memcpy(reinterpret_cast<unsigned*>(&out)+q,&val,4);
            }
            y[idx]=out;
        }
    }
}
template<bool Residual>
int run(const uint4* x,const uint4* w,const uint4* skip,uint4* y,cudaStream_t stream,int mode){
#define RUN(X,Y,M,N,O) mid<Residual,X,Y,M,N,O><<<dim3(40/X,40/Y),X*Y/M*(128/N)*32,0,stream>>>(x,w,skip,y); break
    switch(mode){
    case 0: RUN(8,8,16,32,0);
    case 1: RUN(8,8,16,32,1);
    case 2: RUN(8,8,32,32,1);
    case 3: RUN(8,8,32,16,0);
    case 4: RUN(8,8,32,16,1);
    case 5: RUN(8,8,64,16,0);
    case 6: RUN(8,8,64,16,1);
    case 7: RUN(8,8,16,32,2);
    case 8: RUN(8,8,16,32,4);
    case 9: RUN(8,8,16,32,5);
    case 10: RUN(8,8,32,32,4);
    case 11: RUN(8,8,32,32,5);
    case 12: RUN(8,8,32,16,5);
    default: return 1;
    }
#undef RUN
    return cudaPeekAtLastError()==cudaSuccess ? 0:1;
}
extern "C" int runwide(const uint4* x,const uint4* w,const uint4* skip,uint4* y,cudaStream_t stream,int mode) {
    if(skip)return run<true>(x,w,skip,y,stream,mode);
    return run<false>(x,w,skip,y,stream,mode);
}

}
