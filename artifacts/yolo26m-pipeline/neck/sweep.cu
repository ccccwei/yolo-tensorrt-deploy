#include "gemm.cuh"
template<int O> int test(int mode,const void *x,const void *skip,const void *w,void *y,cudaStream_t s) {
#define V(id,bm,bn,wn,k,stages) case id: return projection::invoke<1024,O,bm,bn,64,wn,k,stages,512>(x,w,y,s,skip)
    switch(mode) {
    V(0,64,128,32,32,3);
    V(1,64,128,32,32,2);
    V(2,64,128,32,32,4);
    V(3,64,128,64,32,3);
    V(4,64,128,64,32,2);
    V(5,64,128,64,32,4);
    V(6,64,256,32,32,2);
    V(7,64,256,32,32,3);
    V(8,64,256,32,32,4);
    V(9,64,256,64,32,2);
    V(10,64,256,64,32,3);
    V(11,64,128,32,64,2);
    V(12,64,128,32,64,3);
    V(13,64,128,64,64,2);
    V(14,64,256,32,64,2);
    V(15,64,256,64,64,2);
    V(16,64,64,32,32,3);
    V(17,64,64,32,32,4);
    }
    if constexpr (O==256) switch(mode) {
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
    if(index==61)return test<512>(mode,x,skip,w,y,s);
    if(index==69)return test<256>(mode,x,skip,w,y,s);
    return -1;
}
