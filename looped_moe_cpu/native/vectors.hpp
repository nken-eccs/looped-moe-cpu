#pragma once
#include <cmath>
#include <cstdint>
#include <sys/mman.h>

#if defined(LOOPED_NEON)
#include <arm_neon.h>
#else
#include <immintrin.h>
#if defined(LOOPED_AVX512)
extern "C" __m512 _ZGVeN16v_tanhf(__m512);
extern "C" __m512 _ZGVeN16v_expf(__m512);
#else
extern "C" __m256 _ZGVdN8v_expf(__m256);
#endif
#endif

namespace lanes {
inline void hint(void *p, size_t n) {
#ifdef MADV_HUGEPAGE
    madvise(p, n, MADV_HUGEPAGE);
#else
    (void)p;
    (void)n;
#endif
}

// Logical groups stay 16 wide on every CPU, including the reduction tree.
#if defined(LOOPED_NEON)
using Vec = float32x4_t;
inline Vec read(const float *p) {
    return vld1q_f32(p);
}
inline void write(float *p, Vec x) {
    vst1q_f32(p, x);
}
inline Vec broadcast(float x) {
    return vdupq_n_f32(x);
}
inline Vec multiply_add(Vec x, Vec y, Vec z) {
    return vfmaq_f32(z, x, y);
}
#elif defined(LOOPED_AVX2)
using Vec = __m256;
inline Vec read(const float *p) {
    return _mm256_loadu_ps(p);
}
inline void write(float *p, Vec x) {
    _mm256_storeu_ps(p, x);
}
inline Vec broadcast(float x) {
    return _mm256_set1_ps(x);
}
inline Vec multiply_add(Vec x, Vec y, Vec z) {
    return _mm256_fmadd_ps(x, y, z);
}
#else
using Vec = __m512;
inline Vec read(const float *p) {
    return _mm512_loadu_ps(p);
}
inline void write(float *p, Vec x) {
    _mm512_storeu_ps(p, x);
}
inline Vec broadcast(float x) {
    return _mm512_set1_ps(x);
}
inline Vec multiply_add(Vec x, Vec y, Vec z) {
    return _mm512_fmadd_ps(x, y, z);
}
#endif
constexpr int width = sizeof(Vec) / sizeof(float), parts = 16 / width;
struct F {
    Vec x[parts];
};
static_assert(sizeof(F) == 64);
inline F load(const float *p) {
    F a;
    for (int i = 0; i < parts; i++)
        a.x[i] = read(p + width * i);
    return a;
}
inline void store(float *p, F a) {
    for (int i = 0; i < parts; i++)
        write(p + width * i, a.x[i]);
}
inline F splat(float x) {
    F a;
    for (auto &v : a.x)
        v = broadcast(x);
    return a;
}
inline F zero() {
    return F{};
}
inline F add(F a, F b) {
    for (int i = 0; i < parts; i++)
        a.x[i] += b.x[i];
    return a;
}
inline F sub(F a, F b) {
    for (int i = 0; i < parts; i++)
        a.x[i] -= b.x[i];
    return a;
}
inline F mul(F a, F b) {
    for (int i = 0; i < parts; i++)
        a.x[i] *= b.x[i];
    return a;
}
inline F div(F a, F b) {
    for (int i = 0; i < parts; i++)
        a.x[i] /= b.x[i];
    return a;
}
inline F madd(F a, F b, F c) {
    for (int i = 0; i < parts; i++)
        c.x[i] = multiply_add(a.x[i], b.x[i], c.x[i]);
    return c;
}
inline float reduce(F a) {
#if defined(LOOPED_AVX512)
    return _mm512_reduce_add_ps(a.x[0]);
#else
    alignas(64) float x[16];
    store(x, a);
    for (int n = 8; n; n /= 2)
        for (int j = 0; j < n; j++)
            x[j] += x[j + n];
    return x[0];
#endif
}
inline void deinterleave(const float *p, F *weights) {
#if defined(LOOPED_NEON)
    for (int i = 0; i < 4; ++i) {
        auto v = vld4q_f32(p + 16 * i);
        for (int k = 0; k < 4; ++k)
            weights[k].x[i] = v.val[k];
    }
#elif defined(LOOPED_AVX2)
    for (int i = 0; i < 2; ++i) {
        const auto idx = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        for (int k = 0; k < 4; ++k)
            weights[k].x[i] = _mm256_i32gather_ps(p + i * 32 + k, idx, 4);
    }
#else
    const auto idx = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    for (int k = 0; k < 4; ++k)
        weights[k].x[0] = _mm512_i32gather_ps(idx, p + k, 4);
#endif
}

} // namespace lanes
#if !defined(LOOPED_AVX512)
#include "nonlinear.hpp"
#endif
namespace lanes {
inline F tanh(F x) {
#if defined(LOOPED_AVX512)
    x.x[0] = _ZGVeN16v_tanhf(x.x[0]);
#else
    for (auto &v : x.x)
        v = hyperbolic(v);
#endif
    return x;
}
inline F exp(F x) {
#if defined(LOOPED_AVX512)
    x.x[0] = _ZGVeN16v_expf(x.x[0]);
#elif defined(LOOPED_AVX2)
    for (auto &v : x.x)
        v = _ZGVdN8v_expf(v);
#else
    for (auto &v : x.x)
        v = exponential(v);
#endif
    return x;
}
} // namespace lanes
