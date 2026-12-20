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
for(int h=1;h<512;h*=2)
        for(int j=0;j<n;j+=2*h) {
            if(h<16) {
                for(int i=j;i<j+h;i++) {
                    float a=x[i],b=x[i+h];
                    x[i]=a+b;
                    x[i+h]=a-b;
                }
            } else {
                for(int i=j;i<j+h;i+=16) {
                    auto a=aie::load_v<16>(x+i);
                    auto b=aie::load_v<16>(x+i+h);
                    aie::store_v(x+i,aie::add(a,b));
                    aie::store_v(x+i+h,aie::sub(a,b));
                }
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
// The output of every row preserves 219's two BF16 scale accumulators.
[[gnu::noinline]] static float project(const float *packet,float *m){
    float v;
    ternary2048(reinterpret_cast<const U*>(packet),reinterpret_cast<U*>(m),&v,1,0);
    return v;
}
extern "C" void layer(const float *packet,float *out,float *m,int *ctl,int mode,int i){
    if(mode==0){
        int index=i<17?(i*2+(ctl[0]&1))%17:i-1;
        if(i>=17) copyf(packet,m+index*136,136); else if(index<15) copyf(packet,m+index*144,144);
        if(i==48){
            prepare(m,0);
            ctl[1]=128;
            ctl[2]=0;
        }
    } else if(mode==1){
        float v=project(packet,m);
        out[i]=v;
        if(ctl[2]==0 || v>m[1600]){
            m[1600]=v;
            m[1601]=(float)(ctl[0]*15520+ctl[2]);
        }
        ctl[2]++;
    } else if(mode==2){
        if(i==120)ctl[1]=32;
    } else {
        out[0]=m[1600];
        out[1]=m[1601];
    }
}
