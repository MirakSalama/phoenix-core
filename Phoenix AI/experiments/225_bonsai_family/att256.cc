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

[[gnu::noinline]] static void rotary(const float *x, const float *gamma,
                                     const float *freq, float pos, float *out) {
    float r = invsqrt(dot(x,x,256)*(1.f/256)+1e-6f);
    for (int j=0;j<256;j++) out[j] = x[j]*r*gamma[j];
    for (int j=0;j<32;j++) {
        float angle = pos*freq[j];
        int quadrant = (int)(angle*0.636619772f+0.5f);
        float t = angle - (float)quadrant*1.57079632679f, z=t*t;
        float s=t*(1+z*(-1.f/6+z*(1.f/120-z/5040)));
        float c=1+z*(-0.5f+z*(1.f/24+z*(-1.f/720+z/40320)));
        float cs = (quadrant&1) ? -s : c, sn = (quadrant&1) ? c : s;
        if (quadrant&2) { cs=-cs; sn=-sn; }
        float a=out[j], b=out[j+32];
        out[j]=a*cs-b*sn;
        out[j+32]=b*cs+a*sn;
    }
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
// Eight heads, two workers per head. Keys and queries retain the original
// 256-wide dot product. Each worker updates 128 independent value channels.
constexpr int Q=1024,G=1280,K=1408,V=1664,PARAM=1792,ACC=2560,OLD=2816;
[[gnu::noinline]] static void absorb(float *m,const float *k,int first) {
    float score=dot(m+Q,k,256)*0.0625f;
    float maxval=first?-1e30f:m[ACC+128];
    float next=score>maxval?score:maxval;
    float a=exp_neg(maxval-next),b=exp_neg(score-next);
    for(int j=0;j<128;j+=16){
        auto old=first?aie::zeros<float,16>():aie::load_v<16>(m+ACC+j);
        aie::store_v(m+ACC+j,aie::add(vmul(old,a),vmul(aie::load_v<16>(k+256+j),b)));
    }
    m[ACC+128]=next;
    m[ACC+129]=(first?0.f:m[ACC+129])*a+b;
}
[[gnu::noinline]] static void finish_head(float *m,float *out,int pos) {
    absorb(m,m+K,pos==0);
    float inv=reciprocal(m[ACC+129]);
    for(int j=0;j<128;j++)
        out[j]=rounded(m[ACC+j]*inv*sigmoid(m[G+j]))*m[PARAM+544+j];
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
            copyf(packet,m+i*136,136);
            if(i==47){
                ctl[4]=(int)m[2048];
                ctl[5]=(int)m[2049];
                prepare(m,ctl[0]);
            }
        } else if(i<816)m[Q+i-48]=project(packet,m);
        else {
            copyf(packet,m+PARAM+(i-816)*136,136);
            if(i==820){
                for(int j=0;j<2;j++){
                    float *a=m+Q+384*j;
                    rotary(a,m+PARAM+256*j,m+PARAM+512,(float)ctl[4],m);
                    copyf(m,a,256);
                }
            }
        }
    } else if(mode==1){
        if(i<3*ctl[4]){
            int j=i%3;
            copyf(packet,m+OLD+136*j,136);
            if(j==2)absorb(m,m+OLD,i==2);
        }
    } else if(mode==2){
        copyf(m+K+i*128,out,128);
    } else if(mode==3){
        finish_head(m,out,ctl[4]);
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
