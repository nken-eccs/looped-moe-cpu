// CPU-only prompt projections. A tile holds 16 tokens by 16 output rows.
// Integer products fit exactly in INT32. Each 32-element quantization group
// gets its own scale and its own FP32 FMA in the same order as the NEON path.
#include "apple_sme.hpp"
#include <arm_sme.h>

extern "C" __arm_locally_streaming __arm_new("za")
bool n2_panel_product(const N2Panel *x, const N2Panel *w, int blocks,
                      int panels, float *output, int stride) {
    // RDSVL reads the streaming vector length even if the compiler places
    // this guard before SMSTART. Plain CNTW can read a different SVE width.
    uint64_t bytes;
    asm volatile("rdsvl %0, #1" : "=r"(bytes));
    if (bytes != 64)
        return false;
    auto all = svptrue_b8();
    auto floats = svptrue_b32();
    // SVE vectors are sizeless. Name each accumulator so the full tile
    // stays in registers across groups without a vector array or reduction.
#define FOR_ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
    for (int b = 0; b < panels; ++b) {
#define INIT(R) svfloat32_t sum##R = svdup_f32(0.f);
        FOR_ROWS(INIT)
#undef INIT
        for (int k = 0; k < blocks; ++k) {
            svzero_za();
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) {
                auto a = svld1_s8(all, x[k].bytes[j]);
                auto v = svld1_s8(all, w[k].bytes[j]);
                svmopa_za32_s8_m(0, all, all, a, v);
            }
            auto scale = svld1_f32(floats, w[k].scale);
#define ACCUMULATE(R)                                                                                  \
    {                                                                                                  \
        auto dot = svread_hor_za32_s32_m(svdup_s32(0), floats, 0, R);                                  \
        auto d = svmul_n_f32_x(floats, scale, x[k].scale[R]);                                           \
        sum##R = svmla_f32_x(floats, sum##R, d, svcvt_f32_s32_x(floats, dot));                         \
    }
            FOR_ROWS(ACCUMULATE)
#undef ACCUMULATE
        }
#define STORE(R) svst1_f32(floats, output + (16 * b + R) * stride, sum##R);
        FOR_ROWS(STORE)
#undef STORE
        x += blocks;
    }
#undef FOR_ROWS
    return true;
}
