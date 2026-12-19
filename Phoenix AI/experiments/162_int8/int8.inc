// 16 output rows per group, 64 signed bytes per row per packet.
// Activations are recoded once at each projection boundary, on the tile.
[[gnu::noinline]] void quant(bfloat16 *x,int n,int32_t *ctl){
  auto peak=aie::zeros<int16_t,16>();
  for(int j=0;j<n;j+=16){
    auto bits=aie::load_v<16>(x+j).cast_to<uint16_t>();
    peak=aie::max(peak,aie::bit_and(bits,aie::broadcast<uint16_t,16>(32767)).cast_to<int16_t>());
  }
  int exponent=aie::reduce_max(peak)>>7;
  int shift=133-(exponent<110?110:exponent);
  ctl[10]=shift;
  auto *dst=reinterpret_cast<int8_t*>(x);
  for(int j=0;j<n;j+=32){
    auto v=aie::to_fixed<int16_t>(aie::load_v<32>(x+j),shift);
    v=aie::min(v,aie::broadcast<int16_t,32>(127));
    aie::store_v(dst+j,v.pack<int8_t>());
  }
}

[[gnu::noinline]] void project(const bfloat16 *o,bfloat16 *m,float *s,int32_t *ctl,int part,int width){
  int group=part/width;
  int col=part-group*width;
  auto *w=reinterpret_cast<const int8_t*>(o);
  auto *x=reinterpret_cast<const int8_t*>(m+ACT)+col*64;
  using Mat=aie::mmul<1,16,8,int8_t,int8_t,acc32>;
  Mat a,b;
  auto v=aie::load_v<16>(x);
  a.mul(v,aie::load_v<128>(w));
  b.mul(v,aie::load_v<128>(w+128));
#pragma clang loop unroll_count(3)
  for(int k=1;k<4;k++){
    v=aie::load_v<16>(x+k*16);
    a.mac(v,aie::load_v<128>(w+k*256));
    b.mac(v,aie::load_v<128>(w+k*256+128));
  }
  ivec sum=aie::concat(a.to_vector<int32_t>(),b.to_vector<int32_t>());
  auto *partial=reinterpret_cast<int32_t*>(s);
  if(col) sum=aie::add(sum,aie::load_v<16>(partial));
  if(col+1==width){
    auto scale=aie::load_v<16>(m+AUX+group*16);
    auto decoded=vmul(aie::to_float<float>(sum,ctl[10]),aie::mul(scale,ones()).to_vector<float>());
    facc result;
    result.from_vector(decoded);
    aie::store_v(m+WORK+group*16,to_bf16(result));
  }else aie::store_v(partial,sum);
}

[[gnu::noinline]] void input8(const bfloat16 *o,bfloat16 *m,float *s,int32_t *ctl,int i){
  int seg=ctl[SEG];
  if(seg==0 || seg==5){consume(o,m,s,ctl,i);return;}
  int pre=seg==1?0:seg==2?4:seg==3?12:15;
  int scales=seg==1?2:seg==3?4:1;
  if(i<pre) {consume(o,m,s,ctl,i);return;}
  int p=i-pre;
  if(p<scales){
    if(!p) quant(m+ACT,seg==4?FFN:HIDDEN,ctl);
    copy(o,m+AUX+p*OBJ,OBJ);
  }else if(seg==1 && p>=2+1536){
    copy(o,m+ACT+(p-1538)*OBJ,OBJ);
  }else project(o,m,s,ctl,p-scales,seg==4?120:32);
}
}
extern "C" void int8_do(bfloat16 *obj,bfloat16 *m,float *s,const bfloat16 *table,int32_t *ctl,int op,int i){
  auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  if(op==0) input8(obj,m,s,ctl,i);
  else if(op==1) produce(obj,m,s,table,ctl,i);
  else{
    if(ctl[SEG]==0) rms(m+HIN,m+WORK,m+ACT,HIDDEN);
    constexpr int in[]={10,1545,517,3856,1936,8};
    constexpr int out[]={0,4,1,2,1,1};
    int next=(ctl[SEG]+1)%6;
    ctl[SEG]=next;ctl[N_IN]=in[next];ctl[N_OUT]=out[next];
  }
  aie::set_rounding(saved);
}
