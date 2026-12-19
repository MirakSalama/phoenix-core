#include <aie_api/aie.hpp>
extern "C" void calc(int *a,int *s,int *r,int bank){
 int tick=s[4]++;
 auto x=(bfloat16*)(s+16);
 for(int j=0;j<2;j++){
  auto w=(bfloat16*)a+1024*j;
  auto u=aie::zeros<accfloat,16>(),v=u,h=u,l=u;
  if(s[2]!=3){
   for(int k=0;k<1024;k+=64){
    u=aie::mac(u,aie::load_v<16>(x+k),aie::load_v<16>(w+k));
    v=aie::mac(v,aie::load_v<16>(x+k+16),aie::load_v<16>(w+k+16));
    h=aie::mac(h,aie::load_v<16>(x+k+32),aie::load_v<16>(w+k+32));
    l=aie::mac(l,aie::load_v<16>(x+k+48),aie::load_v<16>(w+k+48));
   }
   ((float*)r)[4*j]=aie::reduce_add(aie::add(aie::add(u.to_vector<float>(),v.to_vector<float>()),aie::add(h.to_vector<float>(),l.to_vector<float>())));
  }else r[4*j]=a[512*j]^s[3];
  r[4*j+1]=tick*2+bank;r[4*j+2]=s[3];r[4*j+3]=j;
 }
}
