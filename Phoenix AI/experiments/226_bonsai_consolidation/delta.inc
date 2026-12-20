// One tile owns one key head and GROUPS value heads. Input order is
// current activations, history, then immutable GDN parameters and rows.
constexpr int X=640, H=X+K/2, Z=H+(2+GROUPS)*512, GAM=Z+GROUPS*128;
constexpr int CONST=GAM+128, VAL=CONST+128, AB=VAL+GROUPS*128;
using U=uint16_t;
static_assert(AB+2*GROUPS<=7168);
extern "C" void pipeline(const float *src,float *dst,float *m,int mode,int i){
    if(mode==0){
        for(int j=0;j<128;j+=16)
            aie::store_v(m+X+128*i+j,aie::load_v<16>(src+j));
    }else if(mode==1){
        int h=i/4;
        int quarter=i%4;
        const float *x=m+H+h*512+quarter*32;
        float *p=(h<2 ? m : m+VAL-256)+128*h+quarter*32;
        for(int j=0;j<32;j++){
            float v=0;
            for(int a=0;a<4;a++)v+=x[j+a*128]*src[j*4+a];
            p[j]=v*sigmoid(v);
        }
        if(h<2 && quarter==3){
            float *q=m+128*h;
            float inv=invsqrt(dot(q,q,128)+1e-6f);
            for(int j=0;j<128;j++)q[j]=q[j]*inv;
        }
    }else if(mode==2){
        const int row=i/(K/128);
        const int part=i%(K/128);
        const U *x=reinterpret_cast<const U*>(m+X)+part*128;
        float sum=part?m[AB+row]:0.f;
        for(int j=0;j<128;j++){
            float a=__builtin_bit_cast(float,uint32_t(x[j])<<16);
            sum+=a*src[j];
        }
        m[AB+row]=sum;
    }else if(mode==3){
        const int g=i/128;
        const int j=i%128;
        if(j==0){
            for(int a=0;a<128;a+=16)
                aie::store_v(m+256+a,aie::load_v<16>(m+VAL+128*g+a));
            m[384]=exp_neg(m[CONST+GROUPS+g]*softplus(m[AB+g]+m[CONST+g]));
            m[385]=sigmoid(m[AB+GROUPS+g]);
        }
        bonsai_state(src,dst,m,1,j);
    }else{
        float inv=invsqrt(dot(m+512,m+512,128)*(1.f/128)+1e-6f);
        auto packed=reinterpret_cast<U*>(dst);
        for(int j=0;j<128;j++){
            float z=m[Z+128*i+j];
            packed[j]=bf(m[512+j]*inv*m[GAM+j]*z*sigmoid(z));
        }
    }
}
