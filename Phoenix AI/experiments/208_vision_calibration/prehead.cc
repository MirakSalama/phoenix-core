#include <aie_api/aie.hpp>
#include <stdint.h>
static inline int sat(int x){return x< -128?-128:x>127?127:x;}
static inline int scale(int x,int m,int z){
 int64_t v=(int64_t)x*m;
 int hi=v>>29; if((v&1073741823)==536870912 && !(hi&2))--hi;
 return sat(((hi+1)>>1)+z);
}
extern "C" void bench(int *p,int *state,int number){
 int slot=number%4;
 int8_t *x=(int8_t*)p;
 int8_t *a=x+448,*b=x+1728;
 int8_t *out=(int8_t*)(state+320);
 int mode=p[0],mul=p[3],zero=p[4];
 if(mode==1){
  // 8 output rows per tile. Keep partial sums local between depth blocks.
  for(int r=0;r<2;r++)for(int c=0;c<4;c++){
   aie::mmul<4,8,8,int8_t,int8_t,acc32> m;
   for(int k=0;k<5;k++){
    auto u=aie::load_v<32>(a+((slot*2+r)*5+k)*32);
    auto v=aie::load_v<64>(b+(c*5+k)*64);
    if(k==0)m.mul(u,v);else m.mac(u,v);
   }
   int j=(4*r+c)*32;
   auto y=m.to_vector<int32_t>();
   if(!p[1])y=aie::add(y,aie::load_v<32>(state+j));
   aie::store_v(state+j,y);
  }
  for(int i=0;i<8;i++){
   int sum=p[1]?0:state[256+i];
   if(p[5])for(int k=0;k<40;k++)sum+=a[((slot*8+i)/4*5+k/8)*32+i%4*8+k%8];
   state[256+i]=sum;
   if(p[2])for(int j=0;j<32;j++){
    int v=state[(i/4*4+j/8)*32+i%4*8+j%8]+sum*p[5]+p[16+j];
    out[i*32+j]=x[320+scale(v,mul,zero)];
   }
  }
 }else if(mode==2){
  // 96 depthwise 3x3 outputs. Channel parameters travel with each patch.
  for(int j=0;j<24;j++){
   int i=slot*24+j;
   int v;
   v=p[16+i];
   for(int k=0;k<9;k++)v+=(a[9*i+k]+128)*(x[1600+9*i+k]+p[5]);
   out[j]=scale(v,mul,zero);
  }
 }else if(mode==3){
  for(int j=0;j<24;j++){
   int i=slot*24+j,v=-128;
   for(int k=0;k<25;k++){int z=x[64+25*i+k];if(z>v)v=z;}
   out[j]=v;
  }
 }else if(mode==4){
  for(int j=0;j<256;j++){
   int i=slot*256+j;
   int z=a[i]*p[6]+b[i]*p[7]; out[j]=sat((z+32767+((z>>16)&1))>>16);
  }
 }else if(mode==5){
  for(int j=0;j<256;j++)out[j]=x[320+a[slot*256+j]];
 }else if(mode==6){
  for(int j=0;j<32;j++){
   int v=8;for(int k=0;k<16;k++)v+=a[(slot*32+j)*16+k];
   out[j]=v>>4;
  }
 }else for(int j=0;j<256;j++)out[j]=0;
 for(int j=0;j<64;j++)p[j]=state[320+j];
}



