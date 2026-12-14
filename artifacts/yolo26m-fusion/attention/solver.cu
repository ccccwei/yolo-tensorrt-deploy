#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
using namespace std;
struct Row{float lo,hi,e[400];};
__device__ float sumRow(const float *x, unsigned long long bits){
  float a[16];
  int lane=threadIdx.x%32;
  #pragma unroll
  for(int i=0;i<16;++i){
   int j=(i*32+lane);
   a[i]=j<400?x[j]:0.f;
  }
  #pragma unroll
  for(int i=0;i<6;++i){
   int step=bits&15; bits>>=4;
   if(step>=5){
      int k=1<<(step-5);
      #pragma unroll
      for(int j=0;j<16;++j) if(!(j&k))a[j]+=a[j|k];
   }else{
      #pragma unroll
      for(int j=0;j<16;++j)a[j]+=__shfl_xor_sync(~0,a[j],1<<step);
   }
  }
  float t=0;for(int j=0;j<8;j++)t+=a[j];return t;
}
__global__ void trial(const Row *r,int num,unsigned long long *modes,int *scores){
 int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 unsigned long long bits=modes[k];
 int er=0,ap=0;
 for(int i=0;i<num&&min(er,ap)<64;i++){
   auto p=r+i;
   float v=sumRow(p->e,bits),inv;
   asm("rcp.approx.f32 %0,%1;":"=f"(inv):"f"(v));
   float exact=1.f/v;
   er+=exact<p->lo||exact>p->hi; ap+=inv<p->lo||inv>p->hi;
 }
 if(threadIdx.x%32==0)scores[k]=min(er,ap)*2+(ap<er);
}
int main(){
 Row *rows;
 unsigned long long *modes;
 int *scores;
 cudaMallocManaged(&rows,sizeof(Row)*20000);cudaMallocManaged(&modes,8*362880);cudaMallocManaged(&scores,4*362880);
 int n=fread(rows,sizeof(Row),20000,fopen("data","rb"));
 int j[9]={0,1,2,3,4,8,5,6,7},k=0;
 do{
  unsigned long long x=0;
  for(int t=8;t>=0;--t)x=x*16+j[t];
  modes[k++]=x;
 }while(next_permutation(j,j+6));
 trial<<<k/8,256>>>(rows,n,modes,scores);if(cudaDeviceSynchronize())return 2;
 int best=1000;
 for(int t=0;t<k;t++)best=min(best,scores[t]);
 printf("%d rows, best %d\n",n,best);
 for(int t=0;t<k;t++)if(scores[t]<=best+1)printf("%09llx %d\n",modes[t],scores[t]);
}
