#include "micro-body.cuh"
#include <cstdio>
uint4* buf(const char* path, size_t size=1638400) {
    uint4* result;
    cudaMallocManaged(&result, size);
    if (path) {auto f=fopen(path,"rb"); if (!f||fread(result,1,size,f)!=size) abort();fclose(f);}
    return result;
}
int main() {
   auto x = buf("input0.bin"), w=buf("coefcv2.bin",9248*2), skip=buf("input1.bin"), y=buf(nullptr);
   auto ref = (half*)buf("add-old.bin"); auto res=(half*)y;
   yolo_narrow::narrow<true><<<dim3(10,20),128>>>(x,w,skip,y);
   if(cudaDeviceSynchronize()!=cudaSuccess)abort();
   int mismatch=0; double sum=0.0;
   for(int i=0;i<819200;i++) {
       float diff=fabsf((float)ref[i]-(float)res[i]);
       if(diff!=0) {
          if(mismatch<3)printf("row %d actual %.8f expect %.8f\n",i,float(res[i]),float(ref[i]));
          mismatch++;sum+=diff;
       }
   }
   printf("different %d sum %f\n",mismatch,sum);
}
