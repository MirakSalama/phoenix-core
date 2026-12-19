#include "x8_math.h"
// Higher ranks arrive first. Preserve the original row-order tie break.
extern "C" void combine(bfloat16 *dst, const bfloat16 *src, const int32_t *ctl, int j) {
  const int stage=ctl[2], rank=ctl[11], mask=ctl[12];
  if(ctl[3]==3) return;
  if(stage==6){copy(src,dst,OBJ);return;}
  if(stage>=2 && stage<=4) {
    const int size=stage==3 ? ((j&1)==0?512:448) : 256;
    for(int i=0;i<size;i+=16)
      if (((i/16)&mask)>rank) aie::store_v(dst+i,aie::load_v<16>(src+i));
  }
}
