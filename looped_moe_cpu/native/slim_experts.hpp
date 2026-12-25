// AVX2 and NEON. Adjacent codes overlap in the bitstream. Extract both
// from a single window and reuse decoded rows across every routed token.
template <int H>
static void prepare(const float *x, const float *sign, const float *q, n2::Activation *dst) {
    alignas(64) float y[9 * H], z[9 * H];
    // Perform the first butterflies entirely in registers.
    for (int k = 0; k < 9 * H; k += lanes::width) {
        auto a = lanes::read(x + k) * lanes::read(sign + k);
#if defined(LOOPED_AVX2)
        auto b = _mm256_permute_ps(a, 0xb1);
        a = _mm256_blend_ps(a + b, b - a, 0xaa);
        b = _mm256_permute_ps(a, 0x4e);
        a = _mm256_blend_ps(a + b, b - a, 0xcc);
        b = _mm256_permute2f128_ps(a, a, 1);
        a = _mm256_blend_ps(a + b, b - a, 0xf0);
#else
        auto b = vrev64q_f32(a);
        a = vbslq_f32(uint32x4_t{0, ~0u, 0, ~0u}, b - a, a + b);
        auto lo = vget_low_f32(a), hi = vget_high_f32(a);
        a = vcombine_f32(lo + hi, lo - hi);
#endif
        lanes::write(y + k, a);
    }
    for (int step = lanes::width; step < H; step *= 2) {
        for (int j = 0; j < 9 * H; j += 2 * step) {
            for (int k = j; k < j + step; k += lanes::width) {
                const auto a = lanes::read(y + k), b = lanes::read(y + k + step);
                lanes::write(y + k, a + b);
                lanes::write(y + k + step, a - b);
            }
        }
    }
    const auto norm = lanes::broadcast(1.f / sqrtf(float(H)));
    for (int k = 0; k < H; k += lanes::width) {
        lanes::Vec a[9];
        for (int j = 0; j < 9; j++)
            a[j] = lanes::read(y + j * H + k) * norm;
        for (int i = 0; i < 9; i++) {
            auto sum = lanes::broadcast(0.f);
            for (int j = 0; j < 9; j++)
                sum = lanes::multiply_add(lanes::broadcast(q[i * 9 + j]), a[j], sum);
            lanes::write(z + i * H + k, sum);
        }
    }
    for (int j = 0; j < 9 * H / 64; j++) {
        auto &a = dst[j];
        a.d = packed::pack<64>(z + 64 * j, a.x, a.bias);
    }
}

// A group contains 16 overlapping 16-bit Trellis states. With 16 codes
// per iteration the bit offset is always 0 or 16. Specialize these two
// phases and the five possible strides to use constant shifts and loads.
template <int Rate, int Phase, int Pair>
inline void pair_at(const uint32_t *base, const uint32_t *previous, I *w) {
    constexpr int end = Phase + (2 * Pair + 2) * Rate;
    constexpr int word = (end - 1) / 32, shift = 32 * (word + 1) - end;
    const uint32_t *lo = base + word * 32;
    const uint32_t *hi = word ? lo - 32 : previous;
    const int *lookup = oldbook.entry;
#if defined(LOOPED_AVX2)
    auto bits = _mm256_srli_epi32(_mm256_loadu_si256(reinterpret_cast<const I *>(lo)), shift);
    if constexpr (shift + 16 + Rate > 32) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const I *>(hi));
        bits = _mm256_or_si256(bits, _mm256_slli_epi32(x, 32 - shift));
    }
    const auto mask = _mm256_set1_epi32(65535);
    auto first = _mm256_srli_epi32(bits, Rate);
    w[0] = _mm256_i32gather_epi32(lookup, _mm256_and_si256(first, mask), 4);
    w[1] = _mm256_i32gather_epi32(lookup, _mm256_and_si256(bits, mask), 4);
#else
    int pairs[2][4];
    for (int i = 0; i < 4; i++) {
        uint32_t bits = lo[i] >> shift;
        if constexpr (shift + 16 + Rate > 32)
            bits |= hi[i] << (32 - shift);
        pairs[0][i] = lookup[(bits >> Rate) & 65535];
        pairs[1][i] = lookup[bits & 65535];
    }
    std::memcpy(w, pairs, sizeof(pairs));
#endif
}
template <int Rate, int Phase, size_t... Pair>
inline void unpack(const uint32_t *base, const uint32_t *previous, I *out, std::index_sequence<Pair...>) {
    (pair_at<Rate, Phase, Pair>(base, previous, out + Pair * 2), ...);
}
template <int Rate> inline void decode(const uint32_t *tile, int group, I *out) {
    constexpr int nw = (144 * Rate + 31) / 32;
    const int start = (Rate & 1) + group * Rate, word = start / 2;
    auto first = tile + word * 32, prev = tile + (word ? word - 1 : nw - 1) * 32;
    if (start & 1)
        unpack<Rate, 16>(first, prev, out, std::make_index_sequence<8>{});
    else
        unpack<Rate, 0>(first, prev, out, std::make_index_sequence<8>{});
}

// Consume a pair as soon as it is available on single-token steps.
template <int Rate, int Phase, size_t... J>
inline lanes::Vec fused(const uint32_t *base, const uint32_t *prev, const n2::Activation &a,
                        std::index_sequence<J...>) {
    auto low = packed::start(a.bias), high = packed::start(0);
    auto add = [&](auto index) {
        constexpr int j = decltype(index)::value;
        I codes[2];
        pair_at<Rate, Phase, j>(base, prev, codes);
        low = packed::mac(low, codes[0], a.x[j * 2]);
        high = packed::mac(high, codes[1], a.x[j * 2 + 1]);
    };
    (add(std::integral_constant<int, J>{}), ...);
#if defined(LOOPED_NEON)
    return packed::convert(vaddq_s32(low, high));
#else
    return packed::convert(_mm256_add_epi32(low, high));
#endif
}
#if defined(LOOPED_NEON)
#include "neon_decode.hpp"
#endif
template <int rate, bool SINGLE>
static void run_product(const uint32_t *words, int nt, const float *scale, int first, int last,
                        const Work &w) {
#if defined(LOOPED_NEON)
    if constexpr (rate && SINGLE) {
        if (w.fill)
            return neon_single<rate, true>(words, nt, scale, first, last, w);
        if constexpr (rate != 4)
            return neon_single<rate, false>(words, nt, scale, first, last, w);
    }
    if constexpr (!rate) {
        if ((last - first) % 8 == 0) {
            switch(w.count) {
            case 1: return neon_cached<1>(nt, scale, first, last, w);
            case 2: return neon_cached<2>(nt, scale, first, last, w);
            case 3: return neon_cached<3>(nt, scale, first, last, w);
            }
        }
    }
#endif
    constexpr int Width = lanes::width;
    const int nw = (144 * rate + 31) / 32, n = SINGLE ? 1 : w.count;
    lanes::Vec sum[SINGLE ? 1 : MAXBATCH];
    for (int r = first; r < last; r += Width) {
        for (int i = 0; i < n; i++)
            sum[i] = lanes::broadcast(0.f);
        for (int j = 0; j < nt; ++j) {
            const uint32_t *tile = words + ((r / 32) * nt + j) * nw * 32 + r % 32;
            for (int b = 0; b < 9; b++) {
                const int g = 9 * j + b;
                const size_t offset = (size_t(r / Width) * 9 * nt + g) * 16;
                if constexpr (rate && SINGLE) {
                    if (!w.fill) {
                        const auto &a = w.list[0].input[g];
                        const int start = (rate & 1) + b * rate, word = start / 2;
                        auto first = tile + word * 32, prev = tile + (word ? word - 1 : nw - 1) * 32;
                        auto seq = std::make_index_sequence<8>{};
                        auto v = (start & 1) ? fused<rate, 16>(first, prev, a, seq)
                                             : fused<rate, 0>(first, prev, a, seq);
                        sum[0] = lanes::multiply_add(v, lanes::broadcast(a.d), sum[0]);
                        continue;
                    }
                }
                I decoded[16];
                const I *codes;
                if constexpr (rate == 0) {
                    codes = w.stored + offset;
                } else {
                    decode<rate>(tile, b, decoded);
                    if (w.fill)
                        std::memcpy(w.stored + offset, decoded, sizeof(decoded));
                    codes = decoded;
                }
                for (int i = 0; i < n; i++) {
                    const auto &a = w.list[i].input[g];
                    auto v = packed::dot<16>(codes, a.x, a.bias);
                    sum[i] = lanes::multiply_add(v, lanes::broadcast(a.d), sum[i]);
                }
            }
        }
        auto factor = lanes::read(scale + r);
        for (int i = 0; i < n; i++)
            lanes::write(w.list[i].output + r, sum[i] * factor);
    }
}

template <int MODE, bool SINGLE>
static void product(const uint32_t *words, int rate, int nt, const float *scale, int first, int last,
                    const Work &w) {
    if constexpr (MODE == 0)
        return run_product<0, SINGLE>(words, nt, scale, first, last, w);
    switch (rate) {
    case 4:
        return run_product<4, SINGLE>(words, nt, scale, first, last, w);
    case 5:
        return run_product<5, SINGLE>(words, nt, scale, first, last, w);
    case 6:
        return run_product<6, SINGLE>(words, nt, scale, first, last, w);
    case 7:
        return run_product<7, SINGLE>(words, nt, scale, first, last, w);
    case 8:
        return run_product<8, SINGLE>(words, nt, scale, first, last, w);
    default:
        std::abort();
    }
}

template <int rate, bool SINGLE>
static void original(const uint32_t *words, int nt, const float *scale, int first, int last,
                        const Work &w) {
    constexpr int Width = lanes::width;
    const int nw = (144 * rate + 31) / 32, n = SINGLE ? 1 : w.count;
    lanes::Vec sum[SINGLE ? 1 : MAXBATCH];
    for (int r = first; r < last; r += Width) {
        for (int i = 0; i < n; i++)
            sum[i] = lanes::broadcast(0.f);
        for (int j = 0; j < nt; ++j) {
            const uint32_t *tile = words + ((r / 32) * nt + j) * nw * 32 + r % 32;
            for (int b = 0; b < 9; b++) {
                const int g = 9 * j + b;
                const size_t offset = (size_t(r / Width) * 9 * nt + g) * 16;
                if constexpr (rate && SINGLE) {
                    if (!w.fill) {
                        const auto &a = w.list[0].input[g];
                        const int start = (rate & 1) + b * rate, word = start / 2;
                        auto first = tile + word * 32, prev = tile + (word ? word - 1 : nw - 1) * 32;
                        auto seq = std::make_index_sequence<8>{};
                        auto v = (start & 1) ? fused<rate, 16>(first, prev, a, seq)
                                             : fused<rate, 0>(first, prev, a, seq);
                        sum[0] = lanes::multiply_add(v, lanes::broadcast(a.d), sum[0]);
                        continue;
                    }
                }
                I decoded[16];
                const I *codes;
                if constexpr (rate == 0) {
                    codes = w.stored + offset;
                } else {
                    decode<rate>(tile, b, decoded);
                    if (w.fill)
                        std::memcpy(w.stored + offset, decoded, sizeof(decoded));
                    codes = decoded;
                }
                for (int i = 0; i < n; i++) {
                    const auto &a = w.list[i].input[g];
                    auto v = packed::dot<16>(codes, a.x, a.bias);
                    sum[i] = lanes::multiply_add(v, lanes::broadcast(a.d), sum[i]);
                }
            }
        }
        auto factor = lanes::read(scale + r);
        for (int i = 0; i < n; i++)
            lanes::write(w.list[i].output + r, sum[i] * factor);
    }
}

template <int MODE, bool SINGLE>
static void reference(const uint32_t *words, int rate, int nt, const float *scale, int first, int last,
                    const Work &w) {
    if constexpr (MODE == 0)
        return original<0, SINGLE>(words, nt, scale, first, last, w);
    switch (rate) {
    case 4:
        return original<4, SINGLE>(words, nt, scale, first, last, w);
    case 5:
        return original<5, SINGLE>(words, nt, scale, first, last, w);
    case 6:
        return original<6, SINGLE>(words, nt, scale, first, last, w);
    case 7:
        return original<7, SINGLE>(words, nt, scale, first, last, w);
    case 8:
        return original<8, SINGLE>(words, nt, scale, first, last, w);
    default:
        std::abort();
    }
}
