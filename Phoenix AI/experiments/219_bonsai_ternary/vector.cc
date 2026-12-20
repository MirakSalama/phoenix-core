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
    } else if (op==13) {
        // 8 independent F32 projection rows, plus a partial accumulator each.
        const auto data=reinterpret_cast<const uint16_t*>(x);
        float sum=x[4000];
        for(int i=0;i<count;i++) {
            float a=__builtin_bit_cast(float,uint32_t(data[i])<<16);
            sum += a*x[1280+i];
        }
        y[0]=sum;
    } else if(op==1) {
        const auto w=reinterpret_cast<const uint16_t*>(x);
        for(int b=0;b<count;b++) {
            uint32_t half=w[17*b], frac=half&1023, exp=(half>>10)&31;
            uint32_t bits=((exp+112)<<23)|(frac<<13);
            float scale=exp ? __builtin_bit_cast(float,bits) : (float)frac*5.960464477539063e-8f;
            if(half&32768) scale=-scale;
            for(int j=0;j<128;j++) {
                unsigned mask=1u<<(j%16);
                y[b*128+j]=(w[b*17+9+j/16]&mask) ? ((w[b*17+1+j/16]&mask)?scale:-scale):0;
            }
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
    } else if(op==5) {
        for(int i=0;i<count;i++) packed[i]=bf(x[i]*sigmoid(x[i])*x[count+i]);
    } else if(op==6) {
        for(int i=0;i<count;i++) {
            float v=0;
            for(int j=0;j<4;j++) v+=x[j*count+i]*x[4*count+i*4+j];
            y[i]=v*sigmoid(v);
        }
    } else if(op==7) {
        for(int i=0;i<512;i+=128) {
            float inv=invsqrt(dot(x+i,x+i,128)+1e-6f);
            for(int j=0;j<128;j++) y[i+j]=x[i+j]*inv;
        }
    } else if(op==8) {
        for(int i=0;i<6;i++) {
            y[2*i]=exp_neg(x[18+i]*softplus(x[i]+x[12+i]));
            y[2*i+1]=sigmoid(x[6+i]);
        }
    } else if(op==9) {
        for(int i=0;i<768;i+=128) {
            float inv=invsqrt(dot(x+i,x+i,128)*(1.f/128)+1e-6f);
            for(int j=0;j<128;j++) {
                float z=x[768+i+j];
                packed[i+j]=bf(x[i+j]*inv*x[1536+j]*z*sigmoid(z));
            }
        }
    } else if(op==12) {
        float best=x[0];
        int id=0;
        for(int i=1;i<count;i++) if(x[i]>best) { best=x[i]; id=i; }
        y[0]=best;
        y[1]=ctrl[2] ? x[64+id] : (float)(ctrl[3]+id);
    }
}
#endif
