#include "gemm.cuh"
// Use disjoint pair of inputs. Compare output to identical split with configuration zero.
template<int I,int Split>
int bench(const void* a,const void* b,const void* w,void* y,cudaStream_t s,int mode){
#define ENTRY(id,bn,wm,wn,k,stages) case id:return projection::invoke<I,512,64,bn,wm,wn,k,stages,Split>(a,w,y,s,b)
 switch(mode){
 ENTRY(0,128,32,64,32,3);
 ENTRY(1,128,32,64,32,2);
 ENTRY(2,128,32,64,32,4);
 ENTRY(3,128,64,32,32,3);
 ENTRY(4,128,64,64,32,3);
 ENTRY(5,256,32,64,32,2);
 ENTRY(6,256,32,64,32,3);
 ENTRY(7,256,64,64,32,3);
 ENTRY(8,128,32,32,32,3);
 ENTRY(9,128,32,64,64,2);
 ENTRY(10,128,32,64,64,3);
 ENTRY(11,128,64,32,64,2);
 ENTRY(12,128,64,64,64,2);
 ENTRY(13,256,64,64,64,2);
 ENTRY(14,128,64,32,32,4);
 ENTRY(15,128,64,64,32,4);
 ENTRY(16,256,64,32,32,2);
 ENTRY(17,256,64,32,32,3);
 }return -1;
#undef ENTRY
}
extern "C" int run(int split,int mode,const void* a,const void* b,const void* w,void* y,cudaStream_t s){
 return split==512 ? bench<768,512>(a,b,w,y,s,mode):bench<768,256>(a,b,w,y,s,mode);
}
