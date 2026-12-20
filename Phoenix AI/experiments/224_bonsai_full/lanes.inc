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
