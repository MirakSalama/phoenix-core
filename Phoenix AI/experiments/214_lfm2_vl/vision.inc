// Experiment 214. Four tiles along each straight column, each returns 128 BF16.
// Input is private to this tile, previous results flow in the untouched trailer.
using namespace pk;
inline fvec splat(float v){return aie::broadcast<float,16>(v);}
inline fvec load(const bfloat16 *p){return to_f32(aie::load_v<16>(p));}
inline fvec inv(fvec v){auto y=invsqrt16(v);return fmul(y,y);}

extern "C" void bench(int *p,int *state,int number){
  int s=number%4;
  int op=p[0],start=p[1],end=p[2];
  auto x=reinterpret_cast<bfloat16 *>(p+8);
  auto acc=reinterpret_cast<float *>(state);
  auto out=reinterpret_cast<bfloat16 *>(p);
  if(op==1){
    // A[16,24] by B[24,32], accumulated across packets in FP32.
    using Mat=aie::mmul<4,8,4,bfloat16,bfloat16,accauto>;
    for(int j=0;j<8;j++){
      Mat m(start?aie::zeros<float,16>():aie::load_v<16>(acc+j*16));
      for(int k=0;k<3;k++)
        m.mac(aie::load_v<32>(x+(3*s+k)*32),aie::load_v<32>(x+384+(8*k+j)*32));
      aie::store_v(acc+j*16,m.to_vector<float>());
    }
    if(end)for(int j=0;j<8;j++)
      aie::store_v(out+j*16,to_bf16(aie::add(aie::load_v<16>(acc+j*16),load(x+1152+j*16))));
  }else if(op==2){
    // One 768-wide slice for SigLIP2 or four for the 3072-wide projector.
    auto a=start?aie::zeros<accfloat,16>():facc(aie::load_v<16>(acc));
    auto b=start?aie::zeros<accfloat,16>():facc(aie::load_v<16>(acc+16));
    for(int i=0;i<768;i+=16){
      bvec v=aie::load_v<16>(x+i);
      a=aie::mac(a,v,ones()); b=aie::mac(b,v,v);
    }
    aie::store_v(acc,a.to_vector<float>());
    aie::store_v(acc+16,b.to_vector<float>());
    if(end){
      auto scale=splat(p[3]?1.0f/3072:1.0f/768);
      fvec mean=fmul(splat(aie::reduce_add(a.to_vector<float>())),scale);
      fvec second=fmul(splat(aie::reduce_add(b.to_vector<float>())),scale);
      fvec var=aie::max(aie::sub(second,fmul(mean,mean)),0.f);
      aie::store_v(acc+32,mean);
      aie::store_v(acc+48,invsqrt16(aie::add(var,p[3]?1.0e-5f:1.0e-6f)));
    }
  }else if(op==3){
    for(int i=0;i<96;i+=16){
      int j=i+s*96;
      auto v=fmul(aie::sub(load(x+j),aie::load_v<16>(acc+32)),aie::load_v<16>(acc+48));
      aie::store_v(out+i,to_bf16(aie::add(fmul(v,load(x+384+j)),load(x+768+j))));
    }
  }else if(op==4){
    // Two full 256-position softmax rows. Each tile emits half a row.
    auto a=x+(s/2)*256;
    auto hi=load(a);
    for(int i=16;i<256;i+=16)hi=aie::max(hi,load(a+i));
    hi=splat(aie::reduce_max(hi));
    auto den=aie::zeros<float,16>();
    for(int i=0;i<256;i+=16){
      auto z=exp16(fmul(aie::sub(load(a+i),hi),splat(0.125f)));
      aie::store_v(acc+i,z);
      den=aie::add(den,z);
    }
    auto r=inv(splat(aie::reduce_add(den)));
    for(int i=0;i<128;i+=16)
      aie::store_v(out+i,to_bf16(fmul(aie::load_v<16>(acc+(s%2)*128+i),r)));
  }else if(op>=5){
    for(int i=0;i<128;i+=16){
      int j=s*128+i;
      auto v=load(x+j);
      if(op==5) v=aie::add(v,load(x+512+j));
      else if(op==6) v=aie::sub(fmul(v,splat(1.f/127.5f)),1.f);
      else {
        // tanh GELU for the encoder, also an approximation to projector GELU.
        auto z=fmul(v,aie::add(splat(1.5957691216f),fmul(splat(0.0713548163f),fmul(v,v))));
        v=fmul(v,sigmoid(z));
      }
      aie::store_v(out+i,to_bf16(v));
    }
  }
}
