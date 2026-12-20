// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "x8_math.h"

// Each worker receives six independent 128x128 Gated DeltaNet states.
// Rows are indexed by value channel. Each returned head has 128 updated
// rows followed by the query readout, in the original channel order.
extern "C" void bonsai_state(const float *src, float *dst, float *m, int mode, int row) {
    if (mode != 1) {
        float *to = mode == 0 ? m + 128*row : dst;
        const float *from = mode == 0 ? src : m + 512;
        for (int i=0; i<128; i+=16) aie::store_v(to+i, aie::load_v<16>(from+i));
        return;
    }
    const float decay = m[384], beta = m[385];
    fvec dot = aie::zeros<float,16>();
    for (int i=0; i<128; i+=16) {
        auto s = vmul(aie::load_v<16>(src+i), decay);
        aie::store_v(dst+i, s);
        dot = aie::add(dot, vmul(s, aie::load_v<16>(m+128+i)));
    }
    float delta = (m[256+row] - aie::reduce_add(dot)) * beta;
    fvec sum = aie::zeros<float,16>();
    for (int i=0; i<128; i+=16) {
        auto s = aie::add(aie::load_v<16>(dst+i), vmul(aie::load_v<16>(m+128+i),delta));
        aie::store_v(dst+i, s);
        sum = aie::add(sum, vmul(s, aie::load_v<16>(m+i)));
    }
    m[512+row] = aie::reduce_add(sum)*0.08838834764831845f;
}
