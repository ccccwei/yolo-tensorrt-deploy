#include "pe.cuh"
#include <cstdio>
#include <cstring>
using namespace attention_grid;
int main(){
 half2 *x,*w,*s,*y,*ref;
 cudaMallocManaged(&x,204800);cudaMallocManaged(&s,204800);cudaMallocManaged(&w,5120);cudaMallocManaged(&ref,204800);cudaMallocManaged(&y,204800);
 FILE*f=fopen("bench.in","rb");
 if(fread(x,1,204800,f)!=204800||fread(w,1,5120,f)!=5120||fread(s,1,204800,f)!=204800||fread(ref,1,204800,f)!=204800)return 1;
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
 for(int k=0;k<3;k++){
  for(int j=0;j<900;j++){
   if(j==100)cudaEventRecord(a);
   if(k==0)positional<32><<<dim3(5,5,8),64>>>(x,w,s,y);
   if(k==1)positional<64><<<dim3(5,5,4),128>>>(x,w,s,y);
   if(k==2)positional<128><<<dim3(5,5,2),256>>>(x,w,s,y);
  }
  cudaEventRecord(b);if(cudaEventSynchronize(b))return 2;
  int n=0;for(int i=0;i<102400;i++)n+=(reinterpret_cast<unsigned short*>(ref)[i]!=reinterpret_cast<unsigned short*>(y)[i]);
  float ms;cudaEventElapsedTime(&ms,a,b);
  printf("%d %.3f us diffs %d\n",k,ms*1000/800,n);
 }
}
