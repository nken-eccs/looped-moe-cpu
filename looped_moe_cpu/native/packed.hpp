#pragma once
#include "vectors.hpp"
#include <algorithm>
#include <cstring>

// Four adjacent int8 values per output row. Only unsigned-by-signed
// instructions require centering the weights at 128 and correcting the sum.
namespace packed {
#if defined(LOOPED_AVX512) || defined(__AVXVNNI__) || defined(__AVX512VNNI__)
constexpr int center = 128;
#else
constexpr int center = 0;
#endif
#if defined(LOOPED_NEON)
using Bytes = int8x16_t;
using Acc = int32x4_t;
inline Acc start(int) {
    return vdupq_n_s32(0);
}
inline Acc mac(Acc sum, Bytes w, int a) {
    return vdotq_s32(sum, w, vreinterpretq_s8_s32(vdupq_n_s32(a)));
}
// One vector load supplies all four activation lanes. Independent SDOT
// chains hide integer latency without reordering the FP32 group sums.
inline Acc four(Acc acc, const Bytes *w, const int *x) {
    auto a = vreinterpretq_s8_s32(vld1q_s32(x));
    acc = vdotq_laneq_s32(acc, w[0], a, 0);
    acc = vdotq_laneq_s32(acc, w[1], a, 1);
    acc = vdotq_laneq_s32(acc, w[2], a, 2);
    return vdotq_laneq_s32(acc, w[3], a, 3);
}
inline lanes::Vec convert(Acc x) {
    return vcvtq_f32_s32(x);
}
inline float half(float x) {
    return float(static_cast<__fp16>(x));
}
inline float read_half(const char *p) {
    __fp16 h;
    std::memcpy(&h, p, 2);
    return float(h);
}
#elif defined(LOOPED_AVX2)
using Bytes = __m256i;
using Acc = __m256i;
inline Acc start(int bias) {
    return _mm256_set1_epi32(bias);
}
inline Acc mac(Acc sum, Bytes w, int x) {
    const auto a = _mm256_set1_epi32(x);
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(sum, w, a);
#elif defined(__AVX512VNNI__)
    return _mm256_dpbusd_epi32(sum, w, a);
#else
    // Activations are in [-127,127]. Even for a -128 weight the largest
    // pair is 2*128*127, safely below maddubs' signed saturation bound.
    auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
    return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}
inline lanes::Vec convert(Acc x) {
    return _mm256_cvtepi32_ps(x);
}
inline float half(float x) {
    return _cvtsh_ss(_cvtss_sh(x, 0));
}
inline float read_half(const char *p) {
    unsigned short h;
    std::memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}
#endif

#if !defined(LOOPED_AVX512)
template <int Count> inline float pack(const float *p, int *out, int &bias) {
    static_assert(Count == 32 || Count == 64);
#if defined(LOOPED_NEON)
    auto maximum = vdupq_n_f32(0.f);
    for (int i = 0; i < Count; i += 4)
        maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(p + i)));
    const float peak = vmaxvq_f32(maximum);
    const auto inv = vdupq_n_f32(peak == 0 ? 0.f : 127.f / peak);
    for (int i = 0; i < Count; i += 16) {
        auto quant = [&](int j) { return vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + i + j), inv))); };
        auto low = vmovn_s16(vcombine_s16(quant(0), quant(4)));
        auto high = vmovn_s16(vcombine_s16(quant(8), quant(12)));
        vst1q_s32(out + i / 4, vreinterpretq_s32_s8(vcombine_s8(low, high)));
    }
    bias = 0;
#else
    auto maximum = _mm256_setzero_ps();
    for (int i = 0; i < Count; i += 8) {
        auto v = _mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_loadu_ps(p + i));
        maximum = _mm256_max_ps(maximum, v);
    }
    auto m = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    float peak = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
    auto inv = _mm256_set1_ps(peak == 0 ? 0.f : 127.f / peak);
    auto sum = _mm256_setzero_si256();
    for (int i = 0; i < Count; i += 32) {
        auto quant = [&](int j) {
            return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + i + j), inv));
        };
        auto lo = _mm256_packs_epi32(quant(0), quant(8));
        auto hi = _mm256_packs_epi32(quant(16), quant(24));
        auto bytes = _mm256_packs_epi16(lo, hi);
        auto result = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i / 4), result);
        if constexpr (center != 0) {
            auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
    }
    auto total = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    total = _mm_hadd_epi32(total, total);
    bias = -center * _mm_cvtsi128_si32(_mm_hadd_epi32(total, total));
#endif
    return peak / 127.f;
}

template <int Words> inline lanes::Vec dot(const Bytes *w, const int *x, int bias) {
    Acc a = start(bias), b = start(0);
#if defined(LOOPED_NEON)
    static_assert(Words % 8 == 0);
    for (int k = 0; k < Words; k += 8) {
        a = four(a, w + k, x + k);
        b = four(b, w + k + 4, x + k + 4);
    }
    return convert(vaddq_s32(a, b));
#else
#pragma GCC unroll 8
    for (int k = 0; k < Words; k += 2) {
        a = mac(a, w[k], x[k]);
        b = mac(b, w[k + 1], x[k + 1]);
    }
    return convert(_mm256_add_epi32(a, b));
#endif
}
#endif
} // namespace packed
