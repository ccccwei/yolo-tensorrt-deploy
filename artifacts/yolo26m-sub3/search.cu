#define main oldmain
#include "stem.cu"
#undef main
#include <algorithm>
__global__ void search(H* X,H* W,H *bias,H *Y,unsigned char *perms,int* result,int style){
    int trial=blockIdx.x*4+threadIdx.x/32;
    int lane=threadIdx.x%32,r=lane/4,t=lane%4;
    int diff=0;
    for(int c=0;c<4;c++){
        U acc[2]={};
        for(int k=0;k<3;k++){
            U a[4],b[2];
            for(int j=0;j<2;j++){
                half2 v[3];
                for(int h=0;h<2;h++){
                    int idx=k*16+j*8+t*2+h;
                    int o=style==1?idx/3:style==2?idx%9:idx/4;
                    int ch=style==1?idx%3:style==2?idx/9:idx%4;
                    int i=o<9&&ch<3?perms[trial*9+o]*4+ch:39;
                    (h?v[0].y:v[0].x)=X[r*64+i];
                    (h?v[1].y:v[1].x)=X[(r+8)*64+i];
                    (h?v[2].y:v[2].x)=W[(r+8*c)*64+i];
                }
                a[j*2]=bits(v[0]);a[j*2+1]=bits(v[1]);b[j]=bits(v[2]);
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
             :"+r"(acc[0]),"+r"(acc[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
        }
        for(int j=0;j<2;j++){
            half2 v=reinterpret_cast<half2&>(acc[j]);
            for(int z=0;z<2;z++){
                int ch=c*8+t*2+z;
                diff+=__hne(__hadd(z?v.y:v.x,bias[ch]),Y[ch*102400+321+r+j*8]);
            }
        }
    }
    for(int j=16;j>=1;j>>=1)diff+=__shfl_down_sync(0xffffffff,diff,j);
    if(!lane)result[trial]=diff;
}
int main(){
 float* x=data<float>("x0.bin",1228800);
 H* w=data<H>("w.bin",4096);H* b=data<H>("b.bin",64);
 H* ref=data<H>("x1.bin",6553600);
 H* patch=data<H>(nullptr,16*64);
 for(int r=0;r<16;r++)for(int i=0;i<64;i++)patch[r*64+i]=i>=36||i%4==3?0.f:x[i%4*409600+(1+i/12)*640+2*r+1+(i/4)%3];
 unsigned char p[9]={0,1,2,3,4,5,6,7,8};
 int count=362880;
 unsigned char *perms=data<unsigned char>(nullptr,count*9);
 int *result=data<int>(nullptr,count);
 int n=0;
 do{memcpy(perms+n++*9,p,9);}while(std::next_permutation(p,p+9));
 for(int style=0;style<3;style++){
 search<<<count/4,128>>>(patch,w,b,ref,perms,result,style);
 printf("%s\n",cudaGetErrorString(cudaDeviceSynchronize()));
 int i=std::min_element(result,result+count)-result;
 printf("style %d: err %d/512 perm: ",style,result[i]);for(int k=0;k<9;k++)printf("%d",perms[i*9+k]);printf("\n");
 }
}
