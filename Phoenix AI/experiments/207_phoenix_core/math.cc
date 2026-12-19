#include <stdint.h>
#include "weights.h"
// Packed luma in CHW order. Discard the one-cell halo at each layer.
__attribute__((noinline)) static void conv(const int8_t *x,int8_t *y,int n,int ci,int co,const int8_t *w,const int *b,const int *mul,int low){
 int h=n-2;
 for(int o=0;o<co;o++) for(int r=0;r<h;r++) for(int c=0;c<h;c++){
  int s=b[o];
  for(int i=0;i<ci;i++)for(int j=0;j<3;j++){
   auto p=x+i*n*n+(r+j)*n+c;
   auto q=w+((o*ci+i)*3+j)*3;
   s+=p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
  }
  int v=((int64_t)s*mul[o]+(1LL<<33))>>34;
  *y++=v<low?low:v>127?127:v;
 }
}
extern "C" void bench(int32_t *buf,int32_t id){
 int8_t a[3136],b[2304];
 auto x=(int8_t*)buf+(id%4)*1024;
 conv(x,a,16,4,16,w0,b0,mul0,0);
 conv(a,b,14,16,16,w1,b1,mul1,0);
 conv(b,a,12,16,16,w2,b2,mul2,0);
 conv(a,b,10,16,4,w3,b3,mul3,-128);
 for(int i=0;i<256;i++){
  int v=x[(i/64)*256+((i/8)%8+4)*16+4+i%8]+128+b[i];
  ((uint8_t*)buf)[i]=v<0?0:v>255?255:v;
 }
}

