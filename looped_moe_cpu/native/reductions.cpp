// FP32 reductions for the pinned ggml attention and residual kernels.
// Retain the AVX-512 grouping on narrower SIMD even when the host supports
// native FP16 arithmetic. The original functions handle unrelated shapes.
#include "ggml.h"
#include "vectors.hpp"
#include "scalar_exp.hpp"
#include <cstring>
using namespace lanes;

extern "C" {
void fallback_dot_f16_f32(int, float *, size_t, const ggml_fp16_t *, size_t, const float *, size_t, int);
void fallback_dot_f32(int, float *, size_t, const float *, size_t, const float *, size_t, int);
}
static inline F load_half(const ggml_fp16_t *p) {
    F x;
    for (int i = 0; i < parts; i++) {
#if defined(LOOPED_AVX2)
        x.x[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + i * width)));
#else
        x.x[i] = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p + i * width)));
#endif
    }
    return x;
}
static inline float combine(F *s) {
    return reduce(add(add(s[0], s[2]), add(s[1], s[3])));
}
extern "C" void ggml_vec_dot_f16_f32(int n, float *s, size_t bs, const ggml_fp16_t *x, size_t bx,
                                     const float *y, size_t by, int nr) {
    if (n != 128 || nr != 1)
        return fallback_dot_f16_f32(n, s, bs, x, bx, y, by, nr);
    F v[4];
    for (int j = 0; j < 4; j++) {
        auto a = mul(load_half(x + j * 16), load(y + j * 16));
        v[j] = madd(load_half(x + j * 16 + 64), load(y + j * 16 + 64), a);
    }
    *s = reduce(add(add(v[0], v[1]), add(v[2], v[3])));
}
extern "C" void ggml_vec_dot_f32(int n, float *s, size_t bs, const float *x, size_t bx, const float *y,
                                 size_t by, int nr) {
    if (n % 64 || nr != 1)
        return fallback_dot_f32(n, s, bs, x, bx, y, by, nr);
    F v[4] = {};
    for (int i = 0; i < n; i += 64)
        for (int j = 0; j < 4; j++)
            v[j] = madd(load(x + i + j * 16), load(y + i + j * 16), v[j]);
    *s = combine(v);
}

// Same polynomial and order as ggml's 16-lane softmax. Scaling is exact
// for normal powers of two. A masked column has logit -infinity.
static inline Vec soft_exp(Vec x) {
    Vec z = multiply_add(x, broadcast(0x1.715476p0f), broadcast(0x1.8p23f));
    Vec n = z - broadcast(0x1.8p23f);
    Vec b = multiply_add(n, broadcast(-0x1.62e4p-1f), x);
    b = multiply_add(n, broadcast(-0x1.7f7d1cp-20f), b);
    Vec u = b * b;
    Vec high = multiply_add(b, broadcast(0x1.0e4020p-7f), broadcast(0x1.573e2ep-5f));
    Vec mid = multiply_add(b, broadcast(0x1.555e66p-3f), broadcast(0x1.fffdb6p-2f));
    Vec low = multiply_add(b, broadcast(0x1.ffffecp-1f), broadcast(1.f));
    Vec p = multiply_add(multiply_add(high, u, mid), u, low);
#if defined(LOOPED_AVX2)
    auto e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(127)), 23);
    Vec y = p * _mm256_castsi256_ps(e);
    Vec under = _mm256_cmp_ps(n, broadcast(-126.f), _CMP_LT_OQ);
    auto small = _mm256_and_ps(under, _mm256_cmp_ps(n, broadcast(-150.f), _CMP_GE_OQ));
    y = _mm256_andnot_ps(under, y);
    if (_mm256_movemask_ps(small))
#else
    auto e = vshlq_n_u32(vaddq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(127)), 23);
    Vec y = p * vreinterpretq_f32_u32(e);
    auto under = vcltq_f32(n, broadcast(-126.f));
    auto small = vandq_u32(under, vcgeq_f32(n, broadcast(-150.f)));
    y = vbslq_f32(under, broadcast(0.f), y);
    if (vmaxvq_u32(small))
#endif
        for (int i = 0; i < width; i++)
            if (n[i] < -126 && n[i] >= -150)
                y[i] = std::ldexp(p[i], int(n[i]));
    return y;
}
extern "C" double ggml_vec_soft_max_f32(int n, float *y, const float *x, float maximum) {
    double sum = 0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        F t = sub(load(x + i), splat(maximum));
        for (auto &v : t.x)
            v = soft_exp(v);
        store(y + i, t);
        sum += reduce(t);
    }
    for (; i < n; i++) {
        y[i] = scalar_exp(x[i] - maximum);
        sum += y[i];
    }
    return sum;
}
