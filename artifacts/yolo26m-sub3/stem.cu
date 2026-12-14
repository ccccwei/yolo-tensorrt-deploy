#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

using U = unsigned;
using H = half;
__device__ U bits(half2 h) {return reinterpret_cast<U&>(h);}
__device__ H act(H h){
    float x=__half2float(h), y;
    asm("tanh.approx.f32 %0,%1;":"=f"(y):"f"(x*.5f));
    return __float2half(x*(.5f*y+.5f));
}
__global__ void conv(const float *x, const U *w, const H *b, H *out, H *si) {
    const int lane=threadIdx.x%32, t=lane%4, r=lane/4;
    int pos=(blockIdx.x*4+threadIdx.x/32)*16+r;
    U acc[8][2]={};
    #pragma unroll
    for(int k=0;k<3;k++){
        U a[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            int pixel=pos+(j%2)*8;
            int offset=k*4+(j/2)*2+t/2;
            int y=pixel/320*2-1+offset/3;
            int u=pixel%320*2-1+offset%3;
            int index=y*640+u;
            H red=0.0f,green=0.0f,blue=0.0f;
            if(offset<9 && u>=0 && y>=0){
                red=__float2half(x[index]);
                green=__float2half(x[index+409600]);
                blue=__float2half(x[index+819200]);
            }
            a[j]=bits(t%2?__halves2half2(blue,__float2half(0.f)):__halves2half2(red,green));
        }
        #pragma unroll
        for(int col=0;col<8;col++){
            const U *wt=w+(col*8+r)*32+k*8+t;
            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
             :"+r"(acc[col][0]),"+r"(acc[col][1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(wt[0]),"r"(wt[4]));
        }
    }
    for(int j=0;j<2;j++)for(int col=0;col<8;col++){
        half2 v=reinterpret_cast<half2&>(acc[col][j]);
        for(int z=0;z<2;z++){
            int ch=col*8+t*2+z;
            int index=ch*102400+pos+j*8;
            out[index]=__hadd(z?v.y:v.x,b[ch]);
            si[index]=act(out[index]);
        }
    }
}
__global__ void checkact(H* x,H* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 out[i]=act(x[i]);
}
template<typename T>T* data(const char* name,int n){
 T* a;cudaMallocManaged(&a,n*sizeof(T));
 if(name){FILE* f=fopen(name,"rb");if(!f||fread(a,sizeof(T),n,f)!=n)exit(2);fclose(f);}
 return a;
}
void compare(H* a,H* b,int n){
 int diff=0;float maxerr=0;
 for(int i=0;i<n;i++)if(__half2float(a[i])!=__half2float(b[i])){
    if(diff<7)printf("%d: %f vs %f\n",i,float(a[i]),float(b[i]));
    diff++;maxerr=fmaxf(maxerr,fabsf(float(a[i])-float(b[i])));
 }
 printf("diff %d/%d max %g\n",diff,n,maxerr);
}
int main(){
 const int n=6553600;
 float* x=data<float>("x0.bin",1228800);
 U* w=data<U>("w.bin",2048);H* b=data<H>("b.bin",64);
 H* ref=data<H>("x1.bin",n),*refsi=data<H>("x2.bin",n);
 H* out=data<H>(nullptr,n),*si=data<H>(nullptr,n),*test=data<H>(nullptr,n);
 conv<<<1600,128>>>(x,w,b,out,si);checkact<<<n/256,256>>>(ref,test);
 printf("%s\n",cudaGetErrorString(cudaDeviceSynchronize()));
 compare(out,ref,n);compare(si,refsi,n);compare(test,refsi,n);
}
