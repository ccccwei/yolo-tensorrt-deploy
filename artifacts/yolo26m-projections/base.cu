#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace projection {
using U = unsigned;
struct Frag { U x,y,z,w; };
__device__ __forceinline__ void cp(U dest,const uint4* ptr) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dest),"l"(ptr):"memory");
}
__device__ __forceinline__ Frag load(U addr) {
    Frag a;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(addr) : "memory");
    return a;
}
__device__ __forceinline__ void mma(const Frag& a, U b0,U b1,U* c){
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        :"+r"(c[0]),"+r"(c[1]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ half act(half v) {
    float x=__half2float(v), t;
    asm("tanh.approx.f32 %0,%1;":"=f"(t):"f"(0.5f*x));
    return __float2half_rn(x*fmaf(.5f,t,.5f));
}
__device__ __forceinline__ U activate(U x, half2 bias) {
    half2 v; memcpy(&v,&x,4);
    v=__hadd2(v,bias);
    v=__halves2half2(act(v.x),act(v.y)); memcpy(&x,&v,4);
    return x;
}
template<int K>
__device__ __forceinline__ int offset(int row,int col) {
    constexpr int words=K/8;
    return (row*words + (col ^ ((row / (8/words)) & (words-1)))) * 16;
}
template<int Rows,int K,int NT,int I>
__device__ __forceinline__ void input(U addr,const uint4* x,int step){
    static_assert(Rows*(K/8)%NT==0);
    #pragma unroll
    for(int n=0;n<Rows*(K/8)/NT;++n){
        const int id=n*NT+threadIdx.x;
        int row=id/(K/8),col=id%(K/8);
        cp(addr+offset<K>(row,col),x+row*(I/8)+step*(K/8)+col);
    }
}
template<int I,int O,int BM,int BN,int WM,int WN,int K,int S>
__global__ void gemm(const uint4* __restrict__ x, const uint4* __restrict__ w, uint4* y) {
    constexpr int M=WM/16,N=WN/16, nt=32*(BM/WM)*(BN/WN), bytes=(BM+BN)*K*2, steps=I/K;
    static_assert(I%K==0 && O%BN==0 && 6400%BM==0 && WN%32==0 && S>=2 && S<=steps);
    extern __shared__ uint4 ring[];
    const U sm=U(__cvta_generic_to_shared(ring));
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int wm=warp/(BN/WN)*WM,wn=warp%(BN/WN)*WN;
    const int r0=blockIdx.x*BM,c0=blockIdx.y*BN;
    const auto* bias=reinterpret_cast<const half2*>(w+I*O/8)+((c0+wn)/2)+lane%4;
    U acc[M][N*2][2]={};
    x+=r0*(I/8); w+=c0*(I/8);
    #pragma unroll
    for(int s=0;s<S-1;s++){
        input<BM,K,nt,I>(sm+s*bytes,x,s);
        input<BN,K,nt,I>(sm+s*bytes+BM*K*2,w,s);
        asm volatile("cp.async.commit_group;":::"memory");
    }
    #pragma unroll
    for(int s=0;s<steps;++s){
        constexpr int look=S-1;
        asm volatile("cp.async.wait_group %0;"::"n"(S-2):"memory");
        __syncthreads();
        if(s+look<steps){
            const U dst=sm+((s+look)%S)*bytes;
            input<BM,K,nt,I>(dst,x,s+look);
            input<BN,K,nt,I>(dst+BM*K*2,w,s+look);
        }
        asm volatile("cp.async.commit_group;":::"memory");
        const U src=sm+(s%S)*bytes;
        #pragma unroll
        for(int k=0;k<K/16;++k){
            Frag a[M],b[N];
            #pragma unroll
            for(int m=0;m<M;m++)a[m]=load(src+offset<K>(wm+m*16+lane%16,2*k+lane/16));
            #pragma unroll
            for(int n=0;n<N;n++)b[n]=load(src+BM*K*2+offset<K>(wn+n*16+lane%8+(lane/16)*8,2*k+((lane/8)%2)));
            #pragma unroll
            for(int m=0;m<M;m++){
                #pragma unroll
                for(int n=0;n<N;n++){
                    mma(a[m],b[n].x,b[n].y,acc[m][2*n]);
                    mma(a[m],b[n].z,b[n].w,acc[m][2*n+1]);
                }
            }
        }
    }
    // Interleaved filters assign each lane four adjacent output pairs.
    #pragma unroll
    for(int n=0;n<WN/32;++n){
        half2 b[4];
        #pragma unroll
        for(int i=0;i<4;i++)b[i]=bias[n*16+4*i];
        #pragma unroll
        for(int r=0;r<2*M;r++){
            U val[4];
            #pragma unroll
            for(int i=0;i<4;i++)val[i]=activate(acc[r/2][4*n+i][r%2],b[i]);
            y[(r0+wm+r*8+lane/4)*(O/8)+(c0+wn)/8+n*4+lane%4]=make_uint4(val[0],val[1],val[2],val[3]);
        }
    }
}
template<int I,int O,int BM,int BN,int WM,int WN,int K,int S>
int invoke(const void* x,const void* w,void* y,cudaStream_t st) {
    constexpr int bytes=(BM+BN)*K*2*S;
    constexpr int nt=32*(BM/WM)*(BN/WN);
    if constexpr(bytes>49152){
        static const auto ok=cudaFuncSetAttribute(gemm<I,O,BM,BN,WM,WN,K,S>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(ok!=cudaSuccess)return ok;
    }
    gemm<I,O,BM,BN,WM,WN,K,S><<<dim3((I==192?25600:6400)/BM,O/BN),nt,bytes,st>>>(
        (const uint4*)x,(const uint4*)w,(uint4*)y);
    return cudaPeekAtLastError();
}
template<int I,int O>
int run(const void* x,const void* w,void* y,cudaStream_t st,int mode){
#define VARIANT(ID,...) case ID: return invoke<I,O,__VA_ARGS__>(x,w,y,st)
    switch(mode){
        VARIANT(0,128,128,64,64,32,3);
        VARIANT(1,128,128,64,32,32,3);
        VARIANT(2,128,128,32,64,32,3);
        VARIANT(3,128,256,64,64,32,3);
        VARIANT(4,128,256,64,64,32,2);
        VARIANT(5,64,128,32,64,32,3);
        VARIANT(6,128,64,64,32,32,3);
        VARIANT(7,64,256,32,64,32,2);
        VARIANT(8,64,128,32,64,64,3);
        VARIANT(9,128,128,64,64,64,3);
        VARIANT(10,128,128,64,32,64,3);
        VARIANT(11,128,128,32,64,64,3);
    }
    return -1;
#undef VARIANT
}
}
extern "C" int run_k13(const void* x,const void* w,void* y,cudaStream_t st,int mode){
    return projection::run<192,256>(x,w,y,st,mode);
}
extern "C" int run_k25(const void* x,const void* w,void* y,cudaStream_t st,int mode){
    return projection::run<384,512>(x,w,y,st,mode);
}
