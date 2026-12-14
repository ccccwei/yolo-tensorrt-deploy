#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
__global__ void ex(const half *x,float *e) {
 int lane=threadIdx.x%32,r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 x+=r*400;e+=r*400;
 float m=-INFINITY;
 for(int i=lane;i<400;i+=32)m=fmaxf(m,float(x[i]));
 for(int a=1;a<32;a*=2)m=fmaxf(m,__shfl_xor_sync(~0,m,a));
 for(int i=lane;i<400;i+=32)e[i]=__expf(float(x[i])-m);
}
int main(){
 half *x;
 float *y;
 cudaMallocManaged(&x,1280000);cudaMallocManaged(&y,2560000);
 for(int j=0;j<6;j++){
  char name[50];sprintf(name,"in%d",j);
  FILE*f=fopen(name,"rb");if(fread(x,1,1280000,f)!=1280000)return 1;fclose(f);
  ex<<<200,256>>>(x,y);if(cudaDeviceSynchronize())return 2;
  sprintf(name,"exp%d",j);f=fopen(name,"wb");fwrite(y,1,2560000,f);fclose(f);
 }
}
