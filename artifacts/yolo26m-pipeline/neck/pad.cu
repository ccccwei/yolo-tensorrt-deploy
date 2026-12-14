#include "gemm.cuh"
#include "pad.cuh"
template<int O> int test(int mode,const void *x,const void *skip,const void *w,void *y,cudaStream_t s) {
#define V(id,bm,bn,wn,k,stages) case id: return projection::invoke<1024,O,bm,bn,64,wn,k,stages,512>(x,w,y,s,skip)
    switch(mode) {
    V(0,64,128,32,32,3);
    V(1,64,128,32,32,2);
    V(6,64,256,32,32,2);
    }
#undef V
#define V(id,bm,bn,wn,k,stages) case id: return network::invoke<1024,O,bm,bn,64,wn,k,stages,512>(x,w,y,s,skip)
    switch(mode) {
    V(18,128,128,64,32,3);
    V(19,128,128,64,32,2);
    V(20,128,128,64,32,4);
    V(21,128,128,32,32,2);
    V(22,128,128,32,32,3);
    V(23,128,128,32,32,4);
    V(24,128,256,64,32,2);
    V(25,128,256,64,32,3);
    V(26,128,256,32,32,2);
    V(27,128,256,32,32,3);
    V(28,128,128,32,64,2);
    V(29,128,128,32,64,3);
    V(30,128,128,64,64,2);
    V(31,128,256,32,64,2);
    V(32,128,64,32,32,4);
    V(33,128,64,32,32,3);
    V(34,128,64,32,32,2);
    V(35,128,64,32,64,3);
    }
    return -1;
}
extern "C" int run(int index,int mode,const void *x,const void *skip,const void *w,void *y,cudaStream_t s){
    return test<512>(mode,x,skip,w,y,s);
}
