#include <initializer_list>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include "kernel.cuh"
int main(){
    half *x,*y,host[640000],ref[640000];
    if(cudaMalloc(&x,1280000)||cudaMalloc(&y,1280000))return 2;
    char name[100];
    for(int i=0;i<100;i++){
        sprintf(name,"in%d",i);
        FILE *f=fopen(name,"rb");
        if(!f)break;
        if(fread(host,1,1280000,f)!=1280000)return 3;
        fclose(f);
        sprintf(name,"out%d",i);
        f=fopen(name,"rb");
        if(fread(ref,1,1280000,f)!=1280000)return 4;
        fclose(f);
        cudaMemcpy(x,host,1280000,cudaMemcpyHostToDevice);
        soft<<<200,256>>>(x,y);
        if(cudaMemcpy(host,y,1280000,cudaMemcpyDeviceToHost))return 5;
        int n=0;
        for(int j=0;j<640000;j++)n+=memcmp(host+j,ref+j,2)!=0;
        printf("case %d differences %d\n",i,n);
    }
    cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
    for(int nt:{32,64,128,256,512}){
        for(int i=0;i<200;i++)soft<<<51200/nt,nt>>>(x,y);
        cudaEventRecord(a);
        for(int i=0;i<800;i++)soft<<<51200/nt,nt>>>(x,y);
        cudaEventRecord(b);cudaEventSynchronize(b);
        float ms;cudaEventElapsedTime(&ms,a,b);
        printf("threads %d us %.3f\n",nt,ms*1000/800);
    }
}
