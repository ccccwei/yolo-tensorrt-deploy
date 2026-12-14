#include "gemm.cuh"
extern "C" int run(int split,int t,const void* a,const void* b,const void* w,void* y,cudaStream_t st){
switch(t){
#define ENTRY(ID,...) case ID:return projection::invoke<192,256,__VA_ARGS__,128>(a,w,y,st,b)
#include "cases"
} return -1;}
