// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void ternary2048(const uint16_t *__restrict row,
                            uint16_t *__restrict x, float *__restrict scores,
                            int32_t mode, int32_t index) {
    const auto negate = aie::broadcast<uint16_t, 32>(0x8000);
    const auto positive = aie::zeros<uint16_t, 32>();
    aie::accum<accfloat, 32> high = aie::zeros<accfloat, 32>();
    aie::accum<accfloat, 32> low = aie::zeros<accfloat, 32>();
    for (int b = 0; b < 16; ++b) {
        const uint16_t *s = row + b * 18;
        const auto *block = reinterpret_cast<const uint32_t *>(s);
        const bfloat16 hi=__builtin_bit_cast(bfloat16,s[16]);
        const bfloat16 lo=__builtin_bit_cast(bfloat16,s[17]);
        { constexpr int k=0;
            const uint32_t mask = block[k];
            const auto sign = aie::select(negate, positive, aie::mask<32>::from_uint32(mask));
            const uint32_t nz=block[4+k];
            const auto sx = aie::bit_xor(aie::load_v<32>(x + b*128 + k*32), sign);
            const auto signed_x = aie::select(positive, sx, aie::mask<32>::from_uint32(nz)).cast_to<bfloat16>();
            high = aie::mac(high, signed_x, hi);
            low = aie::mac(low, signed_x, lo);
        }
        { constexpr int k=1;
            const uint32_t mask = block[k];
            const auto sign = aie::select(negate, positive, aie::mask<32>::from_uint32(mask));
            const uint32_t nz=block[4+k];
            const auto sx = aie::bit_xor(aie::load_v<32>(x + b*128 + k*32), sign);
            const auto signed_x = aie::select(positive, sx, aie::mask<32>::from_uint32(nz)).cast_to<bfloat16>();
            high = aie::mac(high, signed_x, hi);
            low = aie::mac(low, signed_x, lo);
        }
        { constexpr int k=2;
            const uint32_t mask = block[k];
            const auto sign = aie::select(negate, positive, aie::mask<32>::from_uint32(mask));
            const uint32_t nz=block[4+k];
            const auto sx = aie::bit_xor(aie::load_v<32>(x + b*128 + k*32), sign);
            const auto signed_x = aie::select(positive, sx, aie::mask<32>::from_uint32(nz)).cast_to<bfloat16>();
            high = aie::mac(high, signed_x, hi);
            low = aie::mac(low, signed_x, lo);
        }
        { constexpr int k=3;
            const uint32_t mask = block[k];
            const auto sign = aie::select(negate, positive, aie::mask<32>::from_uint32(mask));
            const uint32_t nz=block[4+k];
            const auto sx = aie::bit_xor(aie::load_v<32>(x + b*128 + k*32), sign);
            const auto signed_x = aie::select(positive, sx, aie::mask<32>::from_uint32(nz)).cast_to<bfloat16>();
            high = aie::mac(high, signed_x, hi);
            low = aie::mac(low, signed_x, lo);
        }
    }
    scores[index] = aie::reduce_add(aie::add(high.to_vector<float>(), low.to_vector<float>()));
}
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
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
[[gnu::noinline]] static float project(const float *packet,float *m){
    float v;
    ternary2048(reinterpret_cast<const U*>(packet),reinterpret_cast<U*>(m),&v,1,0);
    return v;
}
extern "C" void layer(const float *packet,float *out,float *m,int *ctl,int mode,int i){
    // A pair consumes two copies of an odd-length frame, taking alternate
    // packets. Map each packet back to its original position as in 221.
    if(mode==0 || mode==4){
        int n=mode==4 && ctl[3]==2 ? 47 : 17;
        if(i<n){
            int index=i*2+(ctl[0]&1);
            if(index>=n)index-=n;
            if(index<(n==47?43:15)) copyf(packet,m+index*144,144);
            if(mode==4 && i==n-1 && ctl[3]!=1)rotate(m,n==47?6144:2048);
            return;
        }
        i--;
    }
    if(mode==0){
        if(i<48){
            copyf(packet,m+136*i,136);
            if(i==47)prepare(m,ctl[0]);
        } else if(i<560)m[P+i-48]=project(packet,m);
        else if(i<592){
            int part=(i-560)%16;
            int dst=1600+(i-560)/16;
            float a=part?m[dst]:0.f;
            int n=part==15?8:136;
            for(int j=0;j<n;j++)a+=m[2176+136*part+j]*packet[j];
            m[dst]=a;
        } else if(i<606)copyf(packet,m+AUX+136*(i-592),136);
        else copyf(packet,m+HIST+136*(i-606),136);
    } else if(mode==1){
        copyf(m+P+i*128,out,128);
        if(i==2)mix(m);
    } else if(mode==2){
        bonsai_state(packet,out,m,1,i);
    } else if(mode==3){
        gated(m,out);
        ctl[1]=145;ctl[2]=1;ctl[3]=0;
    } else if(mode==4){
        int stage=ctl[3];
        if(stage==0){
            m[RES+i-16]+=project(packet,m);
        } else if(stage==1){
            if(i<48){
                copyf(packet,m+i*136,136);
                if(i==47)prepare(m,ctl[0]);
            } else if(i<51)copyf(packet,m+AUX+(i-48)*136,136);
            else{
                float v=project(packet,m);
                int j=(i-51)/2;
                if(i&1)m[1600]=v;
                else{
                    float g=m[1600];
                    m[P+j]=rounded(g*sigmoid(g)*v)*m[AUX+j];
                }
            }
        } else{
            int j=i-46;
            float v=project(packet,m+(j/128)*1024);
            if(j<128)m[3200+j]=v;
            else if(j<256)m[3200+j-128]+=v;
            else m[RES+j-256]+=m[3200+j-256]+v;
        }
    } else{
        int stage=ctl[3];
        copyf(m+(stage==1?P+i*128:RES),out,128);
        if(i==ctl[2]-1){
            ctl[1]=stage==0?820:431;
            ctl[2]=stage==0?3:1;
            ctl[3]=stage+1;
        }
    }
}
