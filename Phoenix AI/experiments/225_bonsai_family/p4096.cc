#define RW 576
#define SIZE 8640
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void ternary4096(const uint16_t *__restrict row,
                            uint16_t *__restrict x, float *__restrict scores,
                            int32_t mode, int32_t index) {
    if (mode != 1) {
        if (mode >= 2) {
            index = index * 2 + (mode - 2);
            if (index >= 9) index -= 9;
        }
        for (int i = 0; i < RW; i += 8)
            aie::store_v(x + index * RW + i, aie::load_v<8>(row + i));
        return;
    }
    const auto negate = aie::broadcast<uint16_t, 32>(0x8000);
    const auto positive = aie::zeros<uint16_t, 32>();
    aie::accum<accfloat, 32> high = aie::zeros<accfloat, 32>();
    aie::accum<accfloat, 32> low = aie::zeros<accfloat, 32>();
    for (int b = 0; b < 32; ++b) {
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

#define MATRIX ternary4096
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

// Online softmax over successive chunks of up to six history positions.
[[gnu::noinline]] static void attend(const float *x, float *y, int n, int last) {
    float maxval=x[768], total=x[769];
    for(int i=0;i<256;i++) y[i]=x[512+i];
    for(int j=0;j<n;j++) {
        const float *k=x+784+j*512;
        float score=dot(x,k,256)*0.0625f;
        float next=score>maxval ? score : maxval;
        float a=exp_neg(maxval-next), b=exp_neg(score-next);
        for(int i=0;i<256;i+=16) {
            auto old=vmul(aie::load_v<16>(y+i),a);
            auto value=vmul(aie::load_v<16>(k+256+i),b);
            aie::store_v(y+i,aie::add(old,value));
        }
        total=total*a+b;
        maxval=next;
    }
    if(last) {
        float inv=reciprocal(total);
        auto packed=reinterpret_cast<uint16_t*>(y);
        for(int i=0;i<256;i++) packed[i]=bf(y[i]*inv*sigmoid(x[256+i]));
    } else {
        y[256]=maxval;
        y[257]=total;
    }
}

#ifdef ATTENTION
extern "C" void bonsai_attention(const float *src, float *y) {
    const int *ctrl=reinterpret_cast<const int*>(src);
    const float *x=src+16;
    if(ctrl[0]==10) {
        for(int i=0;i<ctrl[1];i++) rotary(x+i*256,x+768,x+1024,src[2],y+i*256);
    } else {
        attend(x,y,ctrl[1],ctrl[2]);
    }
}
#else
extern "C" void bonsai_vector(const float *src, float *y) {
    const int *ctrl=reinterpret_cast<const int*>(src);
    const float *x=src+16;
    auto packed=reinterpret_cast<uint16_t*>(y);
    int op=ctrl[0], count=ctrl[1];
    if (op==14) {
        // Normalized Sylvester transform. Forward signs precede it, inverse signs follow.
        const int block=ctrl[4], mode=ctrl[2];
        for(int i=0;i<count;i++) y[i]=(mode&1)?x[i]*x[1024+i]:x[i];
        for(int h=1;h<block;h*=2) {
            for(int j=0;j<count;j+=2*h) {
                for(int i=j;i<j+h;i++) {
                    float a=y[i],b=y[i+h];
                    y[i]=a+b;
                    y[i+h]=a-b;
                }
            }
        }
        for(int i=0;i<count;i++) {
            float t=y[i]*src[3];
            if(mode&4) packed[i]=bf(t);
            else y[i]=(mode&2)?t*x[1024+i]:t;
        }
    } else if(op==2) {
        y[0]=dot(x,x,count);
    } else if(op==3) {
        float sum=0;
        for(int j=0;j<8;j++) sum+=x[1280+j];
        float factor=invsqrt(sum*src[2]+1e-6f);
        for(int i=0;i<count;i++) packed[i]=bf(x[i]*factor*x[640+i]);
    } else if(op==4) {
        for(int i=0;i<count;i++) {
            float v=x[640+i]+x[1280+i];
            if(ctrl[2]>2) v+=x[1920+i]+x[2560+i];
            if(ctrl[2]>4) v+=x[3200+i];
            y[i]=x[i]+v;
        }
        y[640]=dot(y,y,count);
// Sixteen lanes share the same entry. Lanes 0..7 provide the regular
// unrotated normalization. Each additional lane transforms one full block.
// Keep both the BF16 rounding point and the original butterfly order.
    } else if(op==15) {
        float sum=0;
        for (int j=0;j<8;j++) sum+=x[3072+j];
        float factor=invsqrt(sum*src[2]+1e-6f);
        for (int i=0;i<count;i++) {
            uint32_t rounded=bf(x[i]*factor*x[1024+i]);
            y[i]=__builtin_bit_cast(float,rounded<<16)*x[2048+i];
        }
        for(int h=1;h<count;h*=2) {
            for(int j=0;j<count;j+=2*h) {
                for(int i=j;i<j+h;i++) {
                    float a=y[i],b=y[i+h];
                    y[i]=a+b;
                    y[i+h]=a-b;
                }
            }
        }
        for (int i=0;i<count;i++) {
            float t=y[i]*src[3];
            if(ctrl[4]) packed[i]=bf(t);
            else y[i]=t;
        }

    } else if(op==5) {
        for(int i=0;i<count;i++) packed[i]=bf(x[i]*sigmoid(x[i])*x[count+i]);
    }
}
#endif
// Nine packets form the matrix activation. The final padding word selects
// the vector path. Both workers receive all nine via the original odd split.
extern "C" void dispatch(const uint16_t *row, uint16_t *x, float *scores,
                         int32_t *ctl, int mode, int index) {
    if (mode <= 3) {
        MATRIX(row,x,scores,mode,index);
        if (mode != 1 && index == 8) {
            bool vector_cmd = x[9*RW-1] == 1;
            ctl[0] = vector_cmd ? 0 : x[9*RW-1];
            ctl[1] = vector_cmd ? 1 : 0;
        }
        return;
    }
    // A 5120-wide projection ends on a 16-byte boundary. Vector loads need
    // the result aligned independently of the last incoming packet.
    auto result = reinterpret_cast<float*>(x+((SIZE+31)/32)*32);
    if (mode == 4) {
        for (int i=0;i<RW;i+=8)
            aie::store_v(x+index*RW+i,aie::load_v<8>(row+i));
        if (index == SIZE/RW-1) bonsai_vector(reinterpret_cast<float*>(x),result);
    } else {
        aie::store_v(scores,aie::load_v<16>(result+16*index));
    }
}
