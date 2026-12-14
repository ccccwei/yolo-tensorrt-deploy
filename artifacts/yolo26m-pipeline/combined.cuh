#pragma once
#include "gemm.cuh"
namespace funnel {
using namespace projection;
template<int A,int B>
__device__ __forceinline__ void mul(U (&acc)[A/16][B/8][2], U x, U w, int wm,int wn) {
 const int lane=threadIdx.x%32;
 #pragma unroll
 for(int k=0;k<2;k++){
  Frag a[A/16],b[B/16];
  #pragma unroll
  for(int m=0;m<A/16;m++) a[m]=load(x+offset<32>(wm+m*16+lane%16,2*k+lane/16));
  #pragma unroll
  for(int n=0;n<B/16;n++) b[n]=load(w+offset<32>(wn+n*16+lane%8+lane/16*8,2*k+lane/8%2));
  #pragma unroll
  for(int m=0;m<A/16;m++){
   #pragma unroll
   for(int n=0;n<B/16;n++){
    mma(a[m],b[n].x,b[n].y,acc[m][2*n]);
    mma(a[m],b[n].z,b[n].w,acc[m][2*n+1]);
   }
  }
 }
}
template<int Rows,int NT,int Width>
__device__ __forceinline__ void prefetch(U out,const uint4 *x,int k){
 #pragma unroll
 for(int i=0;i<Rows*4;i+=NT){
    int t=i+threadIdx.x;
    if(t<Rows*4) cp(out+offset<32>(t/4,t%4),x+t/4*(Width/8)+k*4+t%4);
 }
}
template<int M,int N,int WM,int WN,int Stages,int H,int DN>
struct Plan{
 static constexpr int nt=M/WM*(N/WN)*32;
 static constexpr int temp=(M+H)*H*2, bytes=(M+N)*64, feature=M*H*2;
 static constexpr int total=(Stages-1)*bytes+(temp>feature+bytes?temp:feature+bytes);
 static constexpr int DM=M*H*32/nt/DN;
};
template<int M,int N,int WM,int WN,int Stages,int H,int DN>
__global__ void compute(const uint4 *__restrict__ x, const uint4 *__restrict__ a,const uint4 *__restrict__ b,const uint4 *__restrict__ wi,const uint4 *__restrict__ w, uint4* __restrict__ y){
 using P=Plan<M,N,WM,WN,Stages,H,DN>;
 constexpr int nt=P::nt, DM=P::DM, dx=(H/DN), bytes=P::bytes;
 static_assert(DM%16==0 && M%DM==0 && H%DN==0 && M*H==DM*DN*nt/32);
 extern __shared__ uint4 smem[];
 const U sm=U(__cvta_generic_to_shared(smem));
 const int lane=threadIdx.x%32,warp=threadIdx.x/32,r0=blockIdx.x*M,c0=blockIdx.y*N;
 const int dm=warp/dx*DM,dn=warp%dx*DN,wm=warp/(N/WN)*WM,wn=warp%(N/WN)*WN;
 const auto *ibias=reinterpret_cast<const half2*>(wi+H*H/8)+dn/2+lane%4;
 const auto *bias=reinterpret_cast<const half2*>(w+3*H*4*H/8)+(wn+c0)/2+lane%4;
 x+=r0*H/4;
 a+=r0*(H/16);b+=r0*(H/16);
 w+=c0*(3*H/8);
 const U scratch=sm+(Stages-1)*bytes;
 const U mid=sm+Stages*bytes;
 auto tile=[&](int step){
   U dest=sm+step%Stages*bytes;
   if(step<H/16) prefetch<M,nt,H*2>(dest,x,step);
   prefetch<N,nt,H*3>(dest+M*64,w,step);
 };
 #pragma unroll
 for(int s=0;s<H/32;s++){
    U addr=scratch+s*(M+H)*64;
    prefetch<M,nt,H/2>(addr,s<H/64?a:b,s%(H/64));
    prefetch<H,nt,H>(addr+M*64,wi,s);
 }
 asm volatile("cp.async.commit_group;":::"memory");
 #pragma unroll
 for(int s=0;s<Stages-1;s++){
   tile(s);
   asm volatile("cp.async.commit_group;":::"memory");
 }
 U inner[DM/16][DN/8][2]={};
 asm volatile("cp.async.wait_group %0;"::"n"(Stages-1):"memory");
 __syncthreads();
 #pragma unroll
 for(int s=0;s<H/32;s++){
    U addr=scratch+s*(M+H)*64;
    mul<DM,DN>(inner,addr,addr+M*64,dm,dn);
 }
 if constexpr(P::temp>bytes) __syncthreads();
 #pragma unroll
 for(int n=0;n<DN/32;++n){
    #pragma unroll
    for(int r=0;r<DM/8;r++){
      U val[4];
      #pragma unroll
      for(int i=0;i<4;i++) val[i]=activate(inner[r/2][n*4+i][r%2],ibias[n*16+i*4]);
      const int row=dm+r*8+lane/4;
      smem[(Stages*bytes+(dn/32+n)*M*64+offset<32>(row,lane%4))/16]=make_uint4(val[0],val[1],val[2],val[3]);
    }
 }
 U acc[WM/16][WN/8][2]={};
 #pragma unroll
 for(int s=0;s<3*H/32;s++){
   asm volatile("cp.async.wait_group %0;"::"n"(Stages-2):"memory");
   __syncthreads();
   if(s+Stages-1<3*H/32) tile(s+Stages-1);
   asm volatile("cp.async.commit_group;":::"memory");
   U addr=sm+s%Stages*bytes;
   mul<WM,WN>(acc,s<H/16?addr:mid+(s-H/16)*M*64,addr+M*64,wm,wn);
 }
 #pragma unroll
 for(int n=0;n<WN/32;n++){
   #pragma unroll
   for(int r=0;r<WM/8;r++){
     U val[4];
     #pragma unroll
     for(int i=0;i<4;i++) val[i]=activate(acc[r/2][n*4+i][r%2],bias[n*16+i*4]);
     y[(r0+wm+r*8+lane/4)*(H/2)+(wn+c0)/8+n*4+lane%4]=make_uint4(val[0],val[1],val[2],val[3]);
   }
 }
}
template<int H,int M,int N,int WM,int WN,int S,int DN>
int launch(const void* x,const void* a,const void* b,const void* wi,const void* w, void*y,cudaStream_t st){
 using P=Plan<M,N,WM,WN,S,H,DN>;
 if constexpr(P::total>49152){
    static auto status=cudaFuncSetAttribute(compute<M,N,WM,WN,S,H,DN>,cudaFuncAttributeMaxDynamicSharedMemorySize,P::total);
    if(status!=cudaSuccess)return status;
 }
 compute<M,N,WM,WN,S,H,DN><<<dim3((H==64?25600:6400)/M,4*H/N),P::nt,P::total,st>>>((const uint4*)x,(const uint4*)a,(const uint4*)b,(const uint4*)wi,(const uint4*)w,(uint4*)y);
 return cudaPeekAtLastError();
}
}
