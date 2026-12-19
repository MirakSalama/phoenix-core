#include <aie_api/aie.hpp>
#include <stdint.h>
#if 1
constexpr int X=TEXT?1024:256,Y=TEXT?8:384;
#endif
#ifdef USE_relay
extern "C" void relay(int *a,int *b){
 for(int i=0;i<X;i+=8)aie::store_v(b+i,aie::load_v<8>(a+i));
}
#endif
#ifdef USE_work
[[gnu::noinline]] static void compute(int *a,int *s,int *r,int bank){
 // First packet has a fixed magic and a per-launch tag. Header payload starts at word 16.
 if(a[0]==0x65432132 && a[1]==0x45218923){
  for(int j=0;j<(TEXT?528:256);j++)s[j]=a[j];
  s[4]=TEXT?0:-1;
  r[0]=s[3];return;
 }
 int tick=s[4]++;
 if(tick<0){for(int j=0;j<256;j++)s[256+j]=a[j];r[0]=s[3];return;}
 int mode=s[2];
 if(mode==2 && (tick&1)!=bank)return;
 const int half=TEXT?1:16;
 int start=mode==2?0:half*bank;
 int stop=mode==2?half*2:start+half;
 if(mode==3){r[bank*(Y/2)]=a[bank*(X/2)]^s[3];return;}
#if TEXT
 auto x=(bfloat16*)(s+16);
 for(int j=start;j<stop;j++){
  auto w=(bfloat16*)a+1024*j;
  auto u=aie::zeros<accfloat,16>(),v=u,h=u,l=u;
  for(int k=0;k<1024;k+=64){
   u=aie::mac(u,aie::load_v<16>(x+k),aie::load_v<16>(w+k));
   v=aie::mac(v,aie::load_v<16>(x+k+16),aie::load_v<16>(w+k+16));
   h=aie::mac(h,aie::load_v<16>(x+k+32),aie::load_v<16>(w+k+32));
   l=aie::mac(l,aie::load_v<16>(x+k+48),aie::load_v<16>(w+k+48));
  }
  ((float*)r)[4*j]=aie::reduce_add(aie::add(aie::add(u.to_vector<float>(),v.to_vector<float>()),aie::add(h.to_vector<float>(),l.to_vector<float>())));
  r[4*j+1]=tick;r[4*j+2]=s[3];r[4*j+3]=j;
 }
#else
 for(int i=start;i<stop;i++)for(int j=0;j<48;j++){
  auto x=(int8_t*)a+32*i;
  auto w=(int8_t*)(s+128)+32*j;
  int v=s[16+j];
  for(int k=0;k<27;k++)v+=x[k]*w[k];
  int z=(v+31+((v>>6)&1))>>6;
  ((int8_t*)r)[i*48+j]=((int8_t*)(s+64))[128+(z< -128?-128:z>127?127:z)];
 }
#endif
}
#endif
#ifdef USE_work
extern "C" void work(int *a,int *s,int *r,int bank){
 if((a[0]==0x65432132 && a[1]==0x45218923) || s[4]<0){compute(a,s,r,bank);return;}
 int n=s[5];
 for(int j=0;j<n;j++){compute(a,s,r,bank);}
}
#endif
#ifdef USE_merge
extern "C" void merge(int *a,int *b,int *s,int *z){
 int tick=s[4]-1;
 if(tick<0){for(int i=0;i<Y;i++)z[i]=s[3];return;}
 for(int i=0;i<Y;i++){
  bool second=s[2]==2?bool(tick&1):i>=Y/2;
  z[i]=second?b[i]:a[i];
 }
}

#endif


