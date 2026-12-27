// XDNA 1, 16 workers. Same packet and BF16 product contract as dense_ops.cc.
// No weights or instructions come from the chat. Controls are set by the planner.
#include "x8_math.h"
namespace {
constexpr int H=6144, O=6272;
static float negexp(float x){
    if(x < -80.f)return 0;
    int n=(int)(-x*1.44269504f);
    float r=x+n*0.69314718f;
    float p=__builtin_bit_cast(float,(uint32_t)(127-n)<<23);
    return p*(1+r*(1+r*(.5f+r*(.16666667f+r*(.04166667f+r*(.00833333f+r*.00138889f))))));
}
[[gnu::noinline]] static float product(const bfloat16 *w,const bfloat16 *x){
    facc a=aie::zeros<accfloat,16>();
    for(int j=0;j<256;j+=16)
        a=aie::mac(a,aie::load_v<16>(w+j),aie::load_v<16>(x+j));
    return aie::reduce_add(a.to_vector<float>());
}
// GGUF Llama Q/K rows are interleaved. Each pair shares one frequency.
static float rotate(const float *x,int i,const float *cs){
    int p=(i&63)>>1;
    return x[i]*cs[p]+x[i^1]*((i&1)?cs[32+p]:-cs[32+p]);
}
[[gnu::noinline]] static void prepare(float *m,int t,int op){
    int n=(int)m[H+3], k=(int)m[H+4], len=(int)m[H+1]*16;
    float param=m[H+5], *out=m+O;
    int base=t*len;
    for(int j=0;j<len;j++)out[j]=0;
    if(op==1){
        fvec v=aie::zeros<float,16>();
        for(int i=0;i<n;i+=16){
            auto a=aie::load_v<16>(m+i);
            v=aie::add(v,vmul(a,a));
        }
        float r=invsqrt(aie::reduce_add(v)*m[H+6]+param);
        for(int j=0;j<len && base+j<n;j++)out[j]=m[base+j]*r*m[n+base+j];
    }else if(op==2){
        for(int j=0;j<len && base+j<n;j++)out[j]=m[base+j]+m[n+base+j];
    }else if(op==3){
        for(int j=0;j<len && base+j<n;j++)out[j]=rotate(m,base+j,m+n);
    }else if(op==4){
        // The joined FIFO interleaves two 16-float stripes. Emit contiguous
        // [head, K then V] records straight into the XRT history buffer.
        for(int j=0;j<128;j++){
            int slot=(t&1)*16+(j/16)*32+(j%16);
            int head=(t&~1)+slot/128, i=slot%128;
            if(head<n){
                int a=(head/k)*64;
                out[j]=i<64?rotate(m,a+i,m+2*(n/k)*64):m[(n/k)*64+a+i-64];
            }
        }
    }else if(op==6){
        for(int j=0;j<len && base+j<n;j++){
            int i=base+j;
            float z=m[i],e=negexp(z<0?z:-z);
            out[j]=m[n+i]*z*(z<0?e:1.f)*reciprocal(1.f+e);
        }
    }else if(op==7){
        // First occurrence wins ties, including across adjacent output banks.
        int best=0;
        for(int j=1;j<n;j++)if(m[j]>m[best])best=j;
        out[0]=m[n+best];out[1]=m[best];
    }else if(op==8){
        // One of four complete rows, selected on the tile.
        for(int j=0;j<len && base+j<n;j++)out[j]=m[k*n+base+j];
    }
}
// 249 A3. Exact finite normal 24x24 product in four 12-bit limbs.
// Keep the original device helper for special operands and exponent edges.
// Preserve operand sign by XOR, round magnitude once to nearest, ties even.
static inline float product249(float a,float v) {
    const uint32_t x=__builtin_bit_cast(uint32_t,a);
    const uint32_t y=__builtin_bit_cast(uint32_t,v);
    const uint32_t ex=(x>>23)&255, ey=(y>>23)&255;
    const uint32_t e=ex+ey-127;
    if(ex-1>=254 || ey-1>=254 || e-1>=252) return a*v;
    const uint32_t xh=((x>>12)&2047)|2048, xl=x&4095;
    const uint32_t yh=((y>>12)&2047)|2048, yl=y&4095;
    const uint32_t ll=xl*yl;
    const uint32_t mid=xh*yl+xl*yh+(ll>>12);
    const uint32_t hi=xh*yh+(mid>>12);
    const uint32_t lo=((mid&4095)<<12)|(ll&4095);
    const uint32_t shift=1-(hi>>23);
    const uint32_t frac=(hi<<shift)|(lo>>(24-shift));
    const uint32_t rem=(lo<<shift)&0xffffff;
    const uint32_t inc=(rem+0x7fffff+(frac&1))>>24;
    const uint32_t mag=((e-shift)<<23)+frac+inc;
    return __builtin_bit_cast(float,((x^y)&0x80000000u)|mag);
}

// Two queries share one KV sweep. Each has its own causal bound and accumulator.
[[gnu::noinline]] static void attend(const float *p,float *m,int t,int i,int b){
    int count=(int)m[H+3]+b, tier=(int)m[H+4];
    if(t>=(int)m[H+6])return;
    float *s=m+2048+2048*b;
    float *query=m+1024*b+64*t;
    if(i<tier){
        if(i>=count)return;
        fvec v=aie::zeros<float,16>();
        for(int j=0;j<64;j+=16)v=aie::add(v,vmul(aie::load_v<16>(query+j),aie::load_v<16>(p+j)));
        s[i]=aie::reduce_add(v)*0.125f;
        if(i==count-1){
            float mx=s[0],denom=0;
            for(int z=1;z<count;z++)if(s[z]>mx)mx=s[z];
            for(int z=0;z<count;z++){s[z]=negexp(s[z]-mx);denom+=s[z];}
            m[H+8+b]=reciprocal(denom);
        }
    }else if(i-tier<count){
        float a=s[i-tier];
        for(int j=0;j<64;j++)m[O+64*b+j]+=product249(a,p[j+64]);
    }
}
}
extern "C" void run(const float *p,float *y,float *m,int *c,int mode,int i){
    if(mode==0){
        int j=i*2+(c[0]&1);
        if(j>=49)j-=49;
        for(int k=0;k<128;k+=16)aie::store_v(m+j*128+k,aie::load_v<16>(p+k));
        if(i==48){
            int op=(int)m[H];
            c[1]=(int)m[H+1];c[2]=(int)m[H+2];c[3]=0;m[O+1]=0;
            if(op==5){
                m[H+8]=m[H+9]=0;
                for(int j=0;j<128;j++)m[O+j]=0;
            }else if(op==9){
                // Inputs at float offset 1024. Cast disjoint slices into the
                // already consumed region, using the original BF16 rounding.
                aie::set_rounding(aie::rounding_mode::conv_even);
                auto dst=reinterpret_cast<bfloat16*>(m);
                for(int j=0;j<2*(int)m[H+3];j+=1024)cast(m+1024+j,dst+j,1024);
            }else if(op)prepare(m,c[0],op);
            else{
                aie::set_rounding(aie::rounding_mode::conv_even);
                cast(m,reinterpret_cast<bfloat16*>(m+3072),(int)m[H+3]);
            }
        }
    }else if(mode==1){
        if(m[H]==5.f){
            attend(p,m,c[0],i,0);
            if(m[H+7])attend(p,m,c[0],i,1);
            return;
        }
        if(m[H]==9.f){
            int col=c[3], width=(int)m[H+3];
            auto x=reinterpret_cast<const bfloat16*>(m)+col*256;
            auto w=reinterpret_cast<const bfloat16*>(p);
            float a=product(w,x), b=product(w,x+width);
            m[O]=col?m[O]+a:a;
            m[O+2]=col?m[O+2]+b:b;
            if(++col==width/256){
                int j=(int)m[O+1];
                // Only op 9 with 1,280 chunks and a single initial drain.
                if(c[2]==1280)m[O+336+j]=m[O];
                else y[j&15]=m[O];
                m[O+16+j]=m[O+2];
                m[O+1]+=1.f;
                col=0;
            }
            c[3]=col;
            return;
        }
        int packets=c[2]>>4,col=c[3];
        auto x=reinterpret_cast<const bfloat16*>(m+3072);
        float a=product(reinterpret_cast<const bfloat16*>(p),x+col*256);
        m[O]=col?m[O]+a:a;
        if(++col==packets){
            y[(int)m[O+1]]=m[O];
            m[O+1]+=1.f;col=0;
        }
        c[3]=col;
    }else if(m[H]==5.f){
        c[2]=0;
        for(int j=0;j<16;j++)y[j]=m[O+i*16+j]*m[H+8+i/4];
    }else if(m[H]==9.f){
        if(m[H+4]==1.f){
            // First call has consumed 160 gates followed by 160 up rows.
            // Two blocks of 320 float results at O+336 (q0) / O+16 (q1).
            if(!i){
                c[2]=0;
                for(int q=0;q<2;q++){
                    float *block=m+O+336-q*320;
                    for(int j=0;j<160;j++){
                        float z=block[j],e=negexp(z<0?z:-z);
                        block[j]=block[160+j]*z*(z<0?e:1.f)*reciprocal(1.f+e);
                    }
                }
            }
            int base=i<10?336:16;
            aie::store_v(y,aie::load_v<16>(m+O+base+16*(i<10?i:i-10)));
            return;
        }
        int groups=c[1]/2;
        if(i==groups-1)c[2]=0;
        if(i>=groups)aie::store_v(y,aie::load_v<16>(m+O+16+16*(i-groups)));
    }else if(c[2]==0){
        aie::store_v(y,aie::load_v<16>(m+O+16*i));
    }else{
        m[O+1]=0;
        if(m[H+7]){
            for(int j=0;j<16;j++)if((!i&&!j)||y[j]>m[O+2]){
                m[O+2]=y[j];m[O+3]=(float)(i*16+j);
            }
            if(i==c[1]-1){y[0]=m[O+2];y[1]=m[O+3]+c[0]*(c[1]*16)+m[H+6];}
        }
    }
}

