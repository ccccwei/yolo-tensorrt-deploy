#include "combined.cuh"
extern "C" int run(int t,const void* x,const void* a,const void* b,const void* wi,const void* w,void* temp,void*y,cudaStream_t st){
 if(!t) {
    int r=projection::invoke<128,128,64,128,32,32,32,3,64>(a,wi,temp,st,b);
    if(r)return r;
    return projection::invoke<384,512,64,256,32,64,32,2,256>(x,w,y,st,temp);
 }
 switch(t){
 case 1:return funnel::launch<128,64,256,64,128,2,64>(x,a,b,wi,w,y,st);
 case 2:return funnel::launch<128,64,256,64,128,3,64>(x,a,b,wi,w,y,st);
 case 3:return funnel::launch<128,64,256,32,256,2,64>(x,a,b,wi,w,y,st);
 case 4:return funnel::launch<128,64,256,32,256,3,64>(x,a,b,wi,w,y,st);
 case 5:return funnel::launch<128,64,256,64,64,2,32>(x,a,b,wi,w,y,st);
 case 6:return funnel::launch<128,64,256,64,64,2,64>(x,a,b,wi,w,y,st);
 case 7:return funnel::launch<128,64,256,64,64,3,32>(x,a,b,wi,w,y,st);
 case 8:return funnel::launch<128,64,256,64,64,3,64>(x,a,b,wi,w,y,st);
 case 9:return funnel::launch<128,128,256,64,128,2,32>(x,a,b,wi,w,y,st);
 case 10:return funnel::launch<128,128,256,64,128,2,64>(x,a,b,wi,w,y,st);
 case 11:return funnel::launch<128,128,256,128,64,2,32>(x,a,b,wi,w,y,st);
 case 12:return funnel::launch<128,128,256,128,64,2,64>(x,a,b,wi,w,y,st);
 case 13:return funnel::launch<128,128,256,32,256,2,32>(x,a,b,wi,w,y,st);
 case 14:return funnel::launch<128,128,256,32,256,2,64>(x,a,b,wi,w,y,st);
 case 15:return funnel::launch<128,128,256,128,32,2,32>(x,a,b,wi,w,y,st);
 case 16:return funnel::launch<128,128,256,128,32,2,64>(x,a,b,wi,w,y,st);
 case 17:return funnel::launch<128,128,256,64,64,2,32>(x,a,b,wi,w,y,st);
 case 18:return funnel::launch<128,128,256,64,64,2,64>(x,a,b,wi,w,y,st);
 case 19:return funnel::launch<128,128,128,64,128,2,64>(x,a,b,wi,w,y,st);
 case 20:return funnel::launch<128,128,128,64,128,3,64>(x,a,b,wi,w,y,st);
 case 21:return funnel::launch<128,128,128,128,64,2,64>(x,a,b,wi,w,y,st);
 case 22:return funnel::launch<128,128,128,128,64,3,64>(x,a,b,wi,w,y,st);
 case 23:return funnel::launch<128,128,128,128,32,2,32>(x,a,b,wi,w,y,st);
 case 24:return funnel::launch<128,128,128,128,32,2,64>(x,a,b,wi,w,y,st);
 case 25:return funnel::launch<128,128,128,128,32,3,32>(x,a,b,wi,w,y,st);
 case 26:return funnel::launch<128,128,128,128,32,3,64>(x,a,b,wi,w,y,st);
 case 27:return funnel::launch<128,128,128,64,64,2,32>(x,a,b,wi,w,y,st);
 case 28:return funnel::launch<128,128,128,64,64,2,64>(x,a,b,wi,w,y,st);
 case 29:return funnel::launch<128,128,128,64,64,3,32>(x,a,b,wi,w,y,st);
 case 30:return funnel::launch<128,128,128,64,64,3,64>(x,a,b,wi,w,y,st);
 case 31:return funnel::launch<128,64,128,64,64,2,64>(x,a,b,wi,w,y,st);
 case 32:return funnel::launch<128,64,128,64,64,3,64>(x,a,b,wi,w,y,st);
 case 33:return funnel::launch<128,64,128,64,64,4,64>(x,a,b,wi,w,y,st);
 case 34:return funnel::launch<128,64,512,64,128,2,32>(x,a,b,wi,w,y,st);
 case 35:return funnel::launch<128,64,512,64,128,2,64>(x,a,b,wi,w,y,st);
 case 36:return funnel::launch<128,64,512,32,256,2,32>(x,a,b,wi,w,y,st);
 case 37:return funnel::launch<128,64,512,32,256,2,64>(x,a,b,wi,w,y,st);
 case 38:return funnel::launch<128,64,512,64,64,2,32>(x,a,b,wi,w,y,st);
 case 39:return funnel::launch<128,64,512,64,64,2,64>(x,a,b,wi,w,y,st);
}return -1;}
