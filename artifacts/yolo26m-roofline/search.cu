#define main old_main
#include "micro.cu"
#undef main
__global__ void check(const half* a, const half *bias, const half *skip, const half *ref, int* err) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float s=__half2float(skip[i]);
    #pragma unroll
    for (int m=0;m<2;m++){
        float x=m?__half2float(a[i])+__half2float(bias[i%32]):__half2float(__hadd(a[i],bias[i%32]));
        float t;
        asm("tanh.approx.f32 %0, %1;":"=f"(t):"f"(0.5f*x));
        float v[]={t*.5f+.5f, float(__float2half_rn(t))*.5f+.5f,1.f/(1.f+__expf(-x)),1.f/(1.f+expf(-x)),float(__float2half_rn(1.f/(1.f+__expf(-x)))),__frcp_rn(1.f+float(__float2half_rn(__expf(-x))))};
        for(int r=0;r<6;r++){
          for(int h=0;h<2;h++){
             float z=h?float(__float2half_rn(v[r])):v[r];
             float y[]={fmaf(x,z,s),__fadd_rn(__fmul_rn(x,z),s),float(__float2half_rn(x*z))+s,x*z};
             for(int k=0;k<4;k++){
               const int index=((m*6+r)*2+h)*4+k;
               if(__hne(__float2half_rn(y[k]),ref[i]))atomicAdd(err+index,1);
             }
          }
        }
    }
}
int main() {
   auto x=buf("input0.bin"), w=buf("coefcv2.bin",9248*2), skip=buf("input1.bin"),y=buf(nullptr);
   auto ref=(half*)buf("add-old.bin");
   auto err=(int*)buf(nullptr);
   cudaMemset(err,0,4096);
   yolo_narrow::narrow<true><<<dim3(10,20),128>>>(x,w,skip,y);
   check<<<3200,256>>>((half*)y,(half*)w+9216,(half*)skip,ref,err);
   if(cudaDeviceSynchronize()!=cudaSuccess)abort();
   for(int m=0;m<2;m++) for(int r=0;r<6;r++) for(int h=0;h<2;h++) {
      int *v=err+((m*6+r)*2+h)*4;
      printf("%d %d %d: %d %d %d %d\n",m,r,h,v[0],v[1],v[2],v[3]);
   }
}
