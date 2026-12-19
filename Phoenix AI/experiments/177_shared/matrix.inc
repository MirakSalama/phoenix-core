// Scratch in 16-bit words. Stage 3: [0,7680) output, [12800,16896) 4 inputs.
// Stage 4: compress inputs as they arrive. Peak 3*3840+7680=19200.
// After compression: [0,15360) inputs, [15360,16384) output. The weight
// scales at 16896 are loaded afterwards. Residual slices survive both steps.
constexpr int EX=12800,SCALE=16896,RES=19200,SH=20224,POS=14,WIDTH=15;
inline int *shifts(bfloat16 *m){return reinterpret_cast<int*>(m+SH);}
// One projection packet supplies the active rows. Only stages 2 through
// 4 shard output rows between ranks. Width one avoids three unused loads.
[[gnu::noinline]] void project(const bfloat16 *o,bfloat16 *m,float *s,int *ctl,int part,int width){
  int group=width==32 ? part>>5 : part/120, col=part-group*width;
  const int seg=ctl[SEG];
  if(seg>=2 && seg<=4) group=(group<<ctl[13])+ctl[11];
  const int n=ctl[WIDTH],stride=width*64;
  auto *x=reinterpret_cast<const int8_t*>(m+(seg==4?0:EX))+col*64;
  auto *w=reinterpret_cast<const int8_t*>(o);
  // Use 164's single-row primitive for both direct decode and direct
  // fallback. Outputs share the row-zero layout of the wide projection.
  if(n==1){
    using Mat=aie::mmul<1,16,8,int8_t,int8_t,acc32>;
    Mat a,b;
    auto v=aie::load_v<16>(x);
    a.mul(v,aie::load_v<128>(w));
    b.mul(v,aie::load_v<128>(w+128));
#pragma clang loop unroll(disable)
    for(int k=1;k<4;k++){
      v=aie::load_v<16>(x+k*16);
      a.mac(v,aie::load_v<128>(w+k*256));
      b.mac(v,aie::load_v<128>(w+k*256+128));
    }
    auto sum=aie::concat(a.to_vector<int32_t>(),b.to_vector<int32_t>());
    auto *partial=reinterpret_cast<int32_t*>(s);
    if(col) sum=aie::add(sum,aie::load_v<16>(partial));
    if(col+1==width){
      auto scale=aie::load_v<16>(m+SCALE+group*16);
      auto decoded=vmul(aie::to_float<float>(sum,shifts(m)[0]),aie::mul(scale,ones()).to_vector<float>());
      facc result;
      result.from_vector(decoded);
      aie::store_v(m+(seg==3?0:seg==4?15360:WORK)+group*16,to_bf16(result));
    }else aie::store_v(partial,sum);
    return;
  }
  using Mat=aie::mmul<4,16,8,int8_t,int8_t,acc32>;
  Mat a,b;
#pragma clang loop unroll(disable)
  for(int k=0;k<4;k++){
    auto *z=x+k*16;
    auto r=aie::load_v<16>(z);
    auto v=aie::concat(aie::concat(r,aie::load_v<16>(z+stride)),
                       aie::concat(aie::load_v<16>(z+2*stride),aie::load_v<16>(z+3*stride)));
    a.mac(v,aie::load_v<128>(w+k*256));
    b.mac(v,aie::load_v<128>(w+k*256+128));
  }
  auto aa=a.to_vector<int32_t>(),bb=b.to_vector<int32_t>();
#pragma clang loop unroll(disable)
  for(int j=0;j<n;j++){
    auto *partial=reinterpret_cast<int32_t*>(s)+16*j;
    auto sum=aie::concat(aa.extract<8>(j),bb.extract<8>(j));
    if(col)sum=aie::add(sum,aie::load_v<16>(partial));
    if(col+1==width){
      auto scale=aie::load_v<16>(m+SCALE+group*16);
      int shift=shifts(m)[j];
      auto decoded=vmul(aie::to_float<float>(sum,shift),aie::mul(scale,ones()).to_vector<float>());
      facc result;
      result.from_vector(decoded);
      auto *dest=m+(seg==1?WORK+768*j:seg==2?WORK+256*j:seg==3?1920*j:seg==4?15360+256*j:WORK+512*j);
      aie::store_v(dest+16*group,to_bf16(result));
    }else aie::store_v(partial,sum);
  }
}
