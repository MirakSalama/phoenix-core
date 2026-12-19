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
