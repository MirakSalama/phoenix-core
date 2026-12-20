// Host-only, lossless layout conversion. Each lookup contributes 4 or 5 ternary lanes.
#include <cstdint>
#include <cstring>

struct Bits { uint64_t pos[2], used[2]; };

struct Table {
    Bits entries[26][256]{};
    Table() {
        for(int j=0;j<26;j++) for(unsigned b=0;b<256;b++) {
            int stride=j<16?16:j<24?8:2;
            int first=j<16?j:j<24?80+j-16:120+j-24;
            auto &entry=entries[j][b];
            unsigned x=b;
            for(int i=first; i<first+stride*(j<24?5:4); i+=stride) {
                unsigned trit=x*3>>8;
                x=(x*3)&255;
                uint64_t bit=uint64_t(1)<<(i%64);
                if(trit==2) entry.pos[i/64]|=bit;
                if(trit!=1) entry.used[i/64]|=bit;
            }
        }
    }
};
extern "C" __declspec(dllexport) bool pack(const uint8_t *raw,uint16_t *dest,const uint32_t *lut,size_t rows,size_t pitch,size_t count,size_t width) {
    static const Table table;
    for(size_t r=0;r<rows;++r,raw+=pitch*28,dest+=width*18){
      for(size_t j=0;j<count;++j) {
        const uint8_t *src=raw+28*j;
        uint16_t *out=dest+18*j;
        Bits block{};
        for(int j=0;j<26;j++) {
            const auto &b=table.entries[j][src[j]];
            for(int k=0;k<2;k++) {
                block.pos[k]|=b.pos[k];
                block.used[k]|=b.used[k];
            }
        }
        static_assert(sizeof(Bits)==32);
        uint16_t scale;
        std::memcpy(&scale,src+26,2);
        if ((scale & 0x7c00)==0x7c00) return false;
        std::memcpy(out,&block,32);
        std::memcpy(out+16,&lut[scale],4);
      }
      if(count<width)std::memset(dest+count*18,0,36*(width-count));
    }
    return true;
}
