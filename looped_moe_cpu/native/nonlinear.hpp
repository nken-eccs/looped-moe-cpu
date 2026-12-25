#pragma once
#include "tanh_table.hpp"

// Shared rounding points keep the gates and expert selection stable. Each
// polynomial lookup reads one contiguous 32-byte record, including on ARM.
namespace lanes {
inline Vec hyperbolic(Vec x) {
    Vec p[8];
#if defined(LOOPED_AVX2)
    Vec magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
    auto idx = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(magnitude), 21),
                                _mm256_set1_epi32(0x3d400000 >> 21));
    idx = _mm256_min_epi32(_mm256_max_epi32(idx, _mm256_setzero_si256()), _mm256_set1_epi32(31));
    alignas(32) int index[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(index), idx);
    for (int k = 0; k < 8; k += 2) {
        auto a = read(coefficients[index[k]]);
        auto b = read(coefficients[index[k + 1]]);
        p[k] = _mm256_unpacklo_ps(a, b);
        p[k + 1] = _mm256_unpackhi_ps(a, b);
    }
    for (int k = 0; k < 8; k += 4) {
        auto a = p[k], b = p[k + 1], c = p[k + 2], d = p[k + 3];
        p[k] = _mm256_shuffle_ps(a, c, 0x44);
        p[k + 1] = _mm256_shuffle_ps(a, c, 0xee);
        p[k + 2] = _mm256_shuffle_ps(b, d, 0x44);
        p[k + 3] = _mm256_shuffle_ps(b, d, 0xee);
    }
    for (int k = 0; k < 4; k++) {
        auto a = p[k], b = p[k + 4];
        p[k] = _mm256_permute2f128_ps(a, b, 0x20);
        p[k + 4] = _mm256_permute2f128_ps(a, b, 0x31);
    }
#else
    Vec magnitude = vabsq_f32(x);
    auto idx = vsubq_s32(vshrq_n_s32(vreinterpretq_s32_f32(magnitude), 21), vdupq_n_s32(0x3d400000 >> 21));
    idx = vminq_s32(vmaxq_s32(idx, vdupq_n_s32(0)), vdupq_n_s32(31));
    for (int k = 0; k < 8; k += 4) {
        Vec a = read(coefficients[idx[0]] + k), b = read(coefficients[idx[1]] + k);
        Vec c = read(coefficients[idx[2]] + k), d = read(coefficients[idx[3]] + k);
        auto ab = vtrnq_f32(a, b), cd = vtrnq_f32(c, d);
        for (int j = 0; j < 2; j++) {
            p[k + j] = vcombine_f32(vget_low_f32(ab.val[j]), vget_low_f32(cd.val[j]));
            p[k + j + 2] = vcombine_f32(vget_high_f32(ab.val[j]), vget_high_f32(cd.val[j]));
        }
    }
#endif
    Vec t = magnitude - p[0], y = p[1];
    for (int k = 2; k < 8; k++)
        y = multiply_add(t, y, p[k]);
#if defined(LOOPED_AVX2)
    return _mm256_or_ps(y, _mm256_and_ps(x, _mm256_set1_ps(-0.f)));
#else
    return vbslq_f32(vdupq_n_u32(0x80000000), x, y);
#endif
}

#if defined(LOOPED_NEON)
// Match x86 libmvec's single-precision exp range reduction. The ordinary
// interval uses only NEON operations. Handle extreme logits via libm.
inline Vec exponential(Vec x) {
    const Vec offset = broadcast(0x1.8p23f);
    Vec z = multiply_add(x, broadcast(0x1.715476p0f), offset);
    Vec n = z - offset;
    Vec r = vfmsq_n_f32(x, n, 0x1.62e4p-1f);
    r = vfmsq_n_f32(r, n, 0x1.7f7d1cp-20f);
    auto scale = vshlq_n_u32(vaddq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(127)), 23);
    Vec y = multiply_add(r, broadcast(0x1.0fb3fcp-7f), broadcast(0x1.570724p-5f));
    y = multiply_add(r, y, broadcast(0x1.555958p-3f));
    y = multiply_add(r, y, broadcast(0x1.fffe68p-2f));
    y = multiply_add(r, y, broadcast(0x1.fffffcp-1f));
    y = multiply_add(r, y, broadcast(1.f)) * vreinterpretq_f32_u32(scale);
    if (vmaxvq_f32(vabsq_f32(x)) > 0x1.5d589ep+6f)
        for (int i = 0; i < 4; i++)
            if (std::abs(x[i]) > 0x1.5d589ep+6f)
                y[i] = std::exp(x[i]);
    return y;
}
#endif
} // namespace lanes
