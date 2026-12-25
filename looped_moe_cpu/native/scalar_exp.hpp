#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

// Adapted from Arm Optimized Routines expf.c and exp2f_data.c (N=32).
// Copyright (c) 2017-2026, Arm Limited. SPDX-License-Identifier: MIT
// Keep the same FP32 softmax rounding on macOS and Linux, including when
// a negative infinity denotes an empty attention window.
namespace lanes {
inline float scalar_exp(float x) {
    if (x == -INFINITY)
        return 0.f;
    if (!(x >= -104.f && x <= 89.f))
        return std::exp(x);
    static constexpr uint64_t powers[] = {
        0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b,
        0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb,
        0x3feedea64c123422, 0x3feece086061892d, 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429,
        0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
        0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d, 0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
    };
    constexpr double inv = 0x1.71547652b82fep+5, bias = 0x1.8p52;
    const double nearest = std::fma(double(x), inv, bias) - bias;
    const uint64_t k = uint64_t(int64_t(nearest));
    const uint64_t bits = powers[k % 32] + (k << 47);
    double scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    const double r = std::fma(double(x), inv, -nearest);
    const double hi = std::fma(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double lo = std::fma(0x1.62e42ff0c52d6p-6, r, 1.);
    return float(scale * std::fma(hi, r * r, lo));
}
} // namespace lanes

// Select the scalar operation only inside the pinned ggml CPU operations.
#ifdef LOOPED_ATTENTION_EXP
#define expf(x) ::lanes::scalar_exp(x)
#endif
