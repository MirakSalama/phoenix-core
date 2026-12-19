// Hot routines of the Parakeet encoder core program (experiment 012): the GEMM
// step, exp/sigmoid/Swish, the attention key loop and the convolution module,
// compiled -O2 (the rest of the program, pk_core.cc, is -Oz to fit 16 KB).
#include "pk_math.h"

using namespace pk;

namespace pk {

// Fast transcendental helpers built only from native operations: FP32
// products are formed from BF16 pieces with BF16 x BF16 -> FP32 MACs
// (~2^-16 relative), avoiding the emulated FP32 vector multiply (~45 cycles).

// a * b with a split into two BF16 pieces and b = (bh, bl), accumulated onto c.
inline fvec fma_split(fvec c, fvec a, bvec bh, bvec bl) {
  bvec ah, al;
  split2(a, ah, al);
  facc r;
  r.from_vector(c);
  r = aie::mac(r, ah, bh);
  r = aie::mac(r, ah, bl);
  r = aie::mac(r, al, bh);
  return r.to_vector<float>();
}

inline fvec fmul(fvec a, fvec b) {
  bvec bh, bl;
  split2(b, bh, bl);
  return fma_split(aie::zeros<float, 16>(), a, bh, bl);
}

// exp(x) per lane for x <= 0 (clamped at -87): 2^(x log2 e) = 2^n 2^f with
// n = round(t), f in [-1/2, 1/2], degree-4 polynomial (3.6e-6 relative).
[[gnu::noinline]] fvec exp16(fvec x) {
  x = aie::max(x, -87.0f);
  const bvec lh = aie::broadcast<bfloat16, 16>(static_cast<bfloat16>(1.4426950408889634f));
  const bvec ll = aie::broadcast<bfloat16, 16>(static_cast<bfloat16>(
      1.4426950408889634f - static_cast<float>(static_cast<bfloat16>(1.4426950408889634f))));
  const fvec t = fma_split(aie::zeros<float, 16>(), x, lh, ll);
  const ivec n = aie::to_fixed<int32_t>(t, 0);
  const fvec f = aie::sub(t, aie::to_float<float>(n, 0));
  bvec fh, fl;
  split2(f, fh, fl);
  constexpr float c[4] = {0.05592212f, 0.24022107f, 0.69312102f, 1.00000008f};
  fvec p = aie::broadcast<float, 16>(0.00967605f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i)
    p = fma_split(aie::broadcast<float, 16>(c[i]), p, fh, fl);
  return aie::vector_cast<float>(
      aie::add(aie::vector_cast<int32_t>(p), aie::upshift(n, 23)));
}

// sigmoid(x) = 1 / (1 + e) for x >= 0, e / (1 + e) below, e = exp(-|x|);
// 1/d for d in (1, 2]: quadratic start (1.9%) and one Newton step (3.5e-4).
[[gnu::noinline]] fvec sigmoid(fvec x) {
  const fvec e = exp16(aie::min(x, aie::neg(x)));
  const fvec d = aie::add(e, 1.0f);
  bvec dh, dl;
  split2(d, dh, dl);
  fvec r = fma_split(aie::broadcast<float, 16>(-1.45898832f), aie::broadcast<float, 16>(0.32743468f),
                     dh, dl);
  r = fma_split(aie::broadcast<float, 16>(2.11761654f), r, dh, dl);
  const fvec dr = fma_split(aie::zeros<float, 16>(), r, dh, dl);
  r = fmul(r, aie::sub(aie::broadcast<float, 16>(2.0f), dr));
  return aie::select(fmul(e, r), r, aie::ge(x, aie::zeros<float, 16>()));
}

[[gnu::noinline]] fvec swish(fvec x) { return fmul(x, sigmoid(x)); }

// 1/sqrt(v) per lane (bit-trick start, three Newton steps), all in vector
// registers: scalar float multiplies would pull in soft-float code.
[[gnu::noinline]] fvec invsqrt16(fvec v) {
  const aie::vector<int32_t, 16> bits = aie::vector_cast<int32_t>(v);
  fvec y = aie::vector_cast<float>(
      aie::sub(aie::broadcast<int32_t, 16>(0x5f3759df), aie::downshift(bits, 1)));
  const fvec half = vmul(v, 0.5f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i)
    y = vmul(y, aie::sub(aie::broadcast<float, 16>(1.5f), vmul(half, vmul(y, y))));
  return y;
}


}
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
    // 64 x 32 output per column. Each tile holds four 4 x 32 FP32 blocks.
    // A: 16 row blocks x 2 depth blocks, B: 2 depth blocks x 8 output blocks.
    using Mat=aie::mmul<4,8,4,bfloat16,bfloat16,accauto>;
    for(int r=0;r<4;r++){
      const auto a0=aie::load_v<32>(x+256*s+64*r);
      const auto a1=aie::load_v<32>(x+256*s+64*r+32);
      for(int j=0;j<8;j+=2){
        float *c=acc+r*128+j*16;
        Mat m0(start?aie::zeros<float,16>():aie::load_v<16>(c));
        Mat m1(start?aie::zeros<float,16>():aie::load_v<16>(c+16));
        const auto w=x+1024+j*32;
        m0.mac(a0,aie::load_v<32>(w));
        m1.mac(a0,aie::load_v<32>(w+32));
        m0.mac(a1,aie::load_v<32>(w+256));
        m1.mac(a1,aie::load_v<32>(w+288));
        aie::store_v(c,m0.to_vector<float>());
        aie::store_v(c+16,m1.to_vector<float>());
      }
    }
  }else if(op==8){
    // Four drains per completed product. Same bias and BF16 rounding as 214.
    for(int j=0;j<8;j++)
      aie::store_v(out+j*16,to_bf16(aie::add(aie::load_v<16>(acc+128*end+j*16),load(x+j*16))));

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
