// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "x8_math.h"

// One 4096-float packet per tile. The first 16 words select the operation
// and carry control data. Projections consume device-rounded BF16 values.
static inline uint16_t bf(float x) {
    uint32_t bits = __builtin_bit_cast(uint32_t, x);
    return (bits + 32767u + ((bits >> 16) & 1u)) >> 16;
}

[[gnu::noinline]] static float exp_neg(float x) {
    if (x < -80.f) return 0.f;
    int n = (int)(-x*1.44269504f);
    float r = x + (float)n*0.69314718f;
    float power = __builtin_bit_cast(float, (uint32_t)(127-n)<<23);
    return power*(1+r*(1+r*(0.5f+r*(0.16666667f+r*(0.04166667f+r*(0.00833333f+r*0.00138889f))))));
}

[[gnu::noinline]] static float sigmoid(float x) {
    float e = exp_neg(x<0 ? x : -x);
    return (x<0 ? e : 1.f)*reciprocal(1.f+e);
}

static float softplus(float x) {
    // log(1+e) = 2 atanh(e/(2+e)), where 0 <= e <= 1.
    float e = exp_neg(x<0 ? x : -x);
    float y = e*reciprocal(2+e), z=y*y;
    return (x>0 ? x : 0.f)+2*y*(1+z*(1.f/3+z*(1.f/5+z*(1.f/7+z/9))));
}

[[gnu::noinline]] static float dot(const float *x, const float *w, int n) {
    fvec sum = aie::zeros<float,16>();
    for (int i=0;i<n;i+=16)
        sum = aie::add(sum, vmul(aie::load_v<16>(x+i), aie::load_v<16>(w+i)));
    return aie::reduce_add(sum);
}

// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "x8_math.h"

// Each worker receives six independent 128x128 Gated DeltaNet states.
// Rows are indexed by value channel. Each returned head has 128 updated
// rows followed by the query readout, in the original channel order.
extern "C" void bonsai_state(const float *src, float *dst, float *m, int mode, int row) {
    const float decay = m[384], beta = m[385];
    fvec dot = aie::zeros<float,16>();
    for (int i=0; i<128; i+=16) {
        auto s = vmul(aie::load_v<16>(src+i), decay);
        aie::store_v(dst+i, s);
        dot = aie::add(dot, vmul(s, aie::load_v<16>(m+128+i)));
    }
    float delta = (m[256+row] - aie::reduce_add(dot)) * beta;
    fvec sum = aie::zeros<float,16>();
    for (int i=0; i<128; i+=16) {
        auto s = aie::add(aie::load_v<16>(dst+i), vmul(aie::load_v<16>(m+128+i),delta));
        aie::store_v(dst+i, s);
        sum = aie::add(sum, vmul(s, aie::load_v<16>(m+i)));
    }
    m[512+row] = aie::reduce_add(sum)*0.08838834764831845f;
}
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See build.py for the exact earlier arithmetic included ahead of this file.
// One tile owns a head and a 128-channel residual slice.
using U=uint16_t;
constexpr int RES=6528, P=1024, AUX=2176, HIST=4096;
static inline float rounded(float x) {
    return __builtin_bit_cast(float,uint32_t(bf(x))<<16);
}
[[gnu::noinline]] static void copyf(const float *a,float *b,int n) {
    for(int j=0;j<n;j+=8) aie::store_v(b+j,aie::load_v<8>(a+j));
}
[[gnu::noinline]] static void rotate(float *x,int n) {
for (int h=1;h<16;h*=2) {
        for (int j=0;j<n;j+=32) {
            auto [a,b]=aie::interleave_unzip(aie::load_v<16>(x+j),aie::load_v<16>(x+j+16),h);
            auto [u,v]=aie::interleave_zip(aie::add(a,b),aie::sub(a,b),h);
            aie::store_v(x+j,u);
            aie::store_v(x+j+16,v);
        }
    }
    for (int h=16;h<512;h*=2) {
        for (int j=0;j<n/2;j+=16) {
            int i=j+(j&(-h));
            auto a=aie::load_v<16>(x+i);
            auto b=aie::load_v<16>(x+i+h);
            aie::store_v(x+i,aie::add(a,b));
            aie::store_v(x+i+h,aie::sub(a,b));
        }
    }

    auto packed=reinterpret_cast<U*>(x);
    for(int i=0;i<n;i++)packed[i]=bf(x[i]*0.04419417382415922f);
}
[[gnu::noinline]] static void prepare(float *m,int tile) {
    copyf(m+tile*128,m+RES,128);
    float sum=0;
    for(int i=0;i<2048;i+=256)sum+=dot(m+i,m+i,256);
    float factor=invsqrt(sum*(1.f/2048)+1e-6f);
    for(int i=0;i<2048;i++){
        float a=rounded(m[i]*factor*m[2176+i]);
        m[2176+i]=a;
        m[i]=a*m[4352+i];
    }
    rotate(m,2048);
}
[[gnu::noinline]] static void mix(float *m){
    float *a=m+AUX;
    float *p=m+P;
    for(int i=0;i<384;i++) {
        float v=0;
        for(int j=0;j<3;j++)v+=m[HIST+384*j+i]*a[i*4+j];
        v+=p[i]*a[i*4+3];
        p[i]=v*sigmoid(v);
    }
    for(int h=0;h<256;h+=128){
        float inv=invsqrt(dot(p+h,p+h,128)+1e-6f);
        for(int j=0;j<128;j++)m[h+j]=p[h+j]*inv;
    }
    copyf(p+256,m+256,128);
    m[384]=exp_neg(a[1793]*softplus(m[1600]+a[1792]));
    m[385]=sigmoid(m[1601]);
}
[[gnu::noinline]] static void gated(float *m,float *out){
    float inv=invsqrt(dot(m+512,m+512,128)*(1.f/128)+1e-6f);
    for(int j=0;j<128;j++){
        float z=m[P+384+j];
        out[j]=rounded(m[512+j]*inv*m[AUX+1536+j]*z*sigmoid(z))*m[AUX+1664+j];
    }
}
// The output of every row preserves 219's two BF16 scale accumulators.
// One activation vector feeds two matrices, preserving each row's operation order.
[[gnu::noinline]] static void two(const float *a,const float *b,float *m,float *result){
    auto x=reinterpret_cast<const U*>(m);
    auto p=reinterpret_cast<const U*>(a);
    auto q=reinterpret_cast<const U*>(b);
    const auto neg=aie::broadcast<uint16_t,32>(0x8000);
    const auto zero=aie::zeros<uint16_t,32>();
    aie::accum<accfloat,32> ah=aie::zeros<accfloat,32>(),al=ah,bh=ah,bl=ah;
    for(int i=0;i<16;i++){
        auto pa=reinterpret_cast<const uint32_t*>(p+18*i);
        auto pb=reinterpret_cast<const uint32_t*>(q+18*i);
        auto h0=__builtin_bit_cast(bfloat16,p[18*i+16]);
        auto l0=__builtin_bit_cast(bfloat16,p[18*i+17]);
        auto h1=__builtin_bit_cast(bfloat16,q[18*i+16]);
        auto l1=__builtin_bit_cast(bfloat16,q[18*i+17]);
        for(int j=0;j<4;j++){
            auto v=aie::load_v<32>(x+i*128+j*32);
            auto s0=aie::select(neg,zero,aie::mask<32>::from_uint32(pa[j]));
            auto s1=aie::select(neg,zero,aie::mask<32>::from_uint32(pb[j]));
            auto v0=aie::select(zero,aie::bit_xor(v,s0),aie::mask<32>::from_uint32(pa[j+4])).cast_to<bfloat16>();
            auto v1=aie::select(zero,aie::bit_xor(v,s1),aie::mask<32>::from_uint32(pb[j+4])).cast_to<bfloat16>();
            ah=aie::mac(ah,v0,h0);
            al=aie::mac(al,v0,l0);
            bh=aie::mac(bh,v1,h1);
            bl=aie::mac(bl,v1,l1);
        }
    }
    result[0]=aie::reduce_add(aie::add(ah.to_vector<float>(),al.to_vector<float>()));
    result[1]=aie::reduce_add(aie::add(bh.to_vector<float>(),bl.to_vector<float>()));
}

extern "C" void layer(const float *packet,float *out,float *m,int *ctl,int mode,int i){
    // A pair consumes two copies of an odd-length frame, taking alternate
    // packets. Map each packet back to its original position as in 221.
    if(mode==0 || mode==4){
        int n=mode==4 && ctl[3]==2 ? 43 : 17;
        if(i<n){
            int index=i*2+(ctl[0]&1);
            if(index>=n)index-=n;
            copyf(packet,m+index*144,144);
            if(mode==4 && i==n-1 && ctl[3]!=1)rotate(m,n==43?6144:2048);
            return;
        }
        i--;
// Shared routing for all projection stages. Offset j is local to this group.
        const int s=mode==0 ? -1 : ctl[3];
        if(s==-1 || s==1){
            if(i<48){
                copyf(packet,m+136*i,136);
                if(i==47)prepare(m,ctl[0]);
                return;
            }
            if(s==1 && i<51){
                copyf(packet,m+AUX+136*(i-48),136);
                return;
            }
            if(s==-1 && i>=560){
                if(i<592){
                    int part=(i-560)%16;
                    int dst=1600+(i-560)/16;
                    float a=part?m[dst]:0.f;
                    int n=part==15?8:136;
                    for(int j=0;j<n;j++)a+=m[2176+136*part+j]*packet[j];
                    m[dst]=a;
                }else if(i<606)copyf(packet,m+AUX+136*(i-592),136);
                else copyf(packet,m+HIST+136*(i-606),136);
                return;
            }
        }
        int j=i-(s<0?48:s==0?16:s==1?51:42);
        if(!(j&1)){copyf(packet,m+6000,144);return;}
        --j;
        two(m+6000,packet,m+(s==2?(j/128)*1024:0),m+5800);
        if(s==1){
            float g=m[5800];
            m[P+j/2]=rounded(g*sigmoid(g)*m[5801])*m[AUX+j/2];
            return;
        }
        for(int k=0;k<2;k++){
            float v=m[5800+k];
            int r=j+k;
            if(s<0)m[P+r]=v;
            else if(s==0)m[RES+r]+=v;
            else if(r<128)m[3200+r]=v;
            else if(r<256)m[3200+r-128]+=v;
            else m[RES+r-256]+=m[3200+r-256]+v;
        }

    } else if(mode==1){
        copyf(m+P+i*128,out,128);
        if(i==2)mix(m);
    } else if(mode==2){
        bonsai_state(packet,out,m,1,i);
    } else if(mode==3){
        gated(m,out);
        ctl[1]=145;ctl[2]=1;ctl[3]=0;
    } else{
        int stage=ctl[3];
        copyf(m+(stage==1?P+i*128:RES),out,128);
        if(i==ctl[2]-1){
            ctl[1]=stage==0?820:427;
            ctl[2]=stage==0?3:1;
            ctl[3]=stage+1;
        }
    }
}
