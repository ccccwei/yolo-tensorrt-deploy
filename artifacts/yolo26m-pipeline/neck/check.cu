#include "previous.cuh"
#include <gemm.cuh>
extern "C" int run(int index,int mode,const void *x,const void *skip,const void *w,void *y,cudaStream_t s) {
    if(index==61) switch(mode){
        case 0: return previous::invoke<1024,512,64,128,64,32,32,3,512>(x,w,y,s,skip);
        case 1: return projection::invoke<1024,512,64,128,64,32,32,3,512>(x,w,y,s,skip);
        case 36:return projection::invoke<1024,512,128,256,64,64,32,4,512>(x,w,y,s,skip);
    }
    if(index==69) switch(mode){
        case 18: return previous::invoke<1024,256,128,128,64,64,32,3,512>(x,w,y,s,skip);
        case 42: return projection::invoke<1024,256,256,256,64,64,32,2,512>(x,w,y,s,skip);
    }
    return -1;
}
