#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
__global__ void soft(const half *x,half *y,int mode) {
 int lane=threadIdx.x%32, r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 x+=r*400; y+=r*400;
 float e[16],s[8],m=-INFINITY;
 #pragma unroll
 for(int i=0;i<16;i++){e[i]=((i*32+lane)/2 + (i*32+lane)%2*256<400)?float(x[(i*32+lane)/2 + (i*32+lane)%2*256]):-INFINITY;m=fmaxf(m,e[i]);}
 #pragma unroll
 for(int a=1;a<32;a*=2)m=fmaxf(m,__shfl_xor_sync(~0,m,a));
 #pragma unroll
 for(int i=0;i<16;i++) {
  float t=e[i]-m;
  e[i]=mode%2?__expf(t):expf(t);
 }
 #pragma unroll
 for(int i=0;i<8;i++) {
   s[i]=e[i*2]+e[i*2+1];
   #pragma unroll
   for(int j=0;j<5;j++)s[i]+=__shfl_xor_sync(~0,s[i],1<<((mode&2)?j:4-j));
 }
 #pragma unroll
 for(int j=0;j<3;j++){
   int a=(mode&4)?1<<j:4>>j;
   for(int i=0;i<8;i++)if(!(i&a))s[i]+=s[i|a];
 }
 float inv;asm("rcp.approx.f32 %0,%1;":"=f"(inv):"f"(s[0]));
 #pragma unroll
 for(int i=0;i<16;i++)if((i*32+lane)/2 + (i*32+lane)%2*256<400){
  float t=float(half(e[i]));
  y[(i*32+lane)/2 + (i*32+lane)%2*256]=half(mode&8?t*inv:t/s[0]);
 }
}
int main(){
 half *x,*y,*ref;
 cudaMallocManaged(&x,1280000);cudaMallocManaged(&y,1280000);cudaMallocManaged(&ref,1280000);
 fread(x,1,1280000,fopen("in0","rb"));fread(ref,1,1280000,fopen("out0","rb"));
 for(int i=9;i<16;i+=2){
 soft<<<200,256>>>(x,y,i);cudaDeviceSynchronize();
 int n=0;for(int j=0;j<640000;j++)n+=float(ref[j])!=float(y[j]);
 printf("%d %d\n",i,n);}
}
