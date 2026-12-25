// A circular Trellis row contains 144 overlapping 16-bit states. Join
// adjacent words in a 64-bit register so even straddling states use one
// constant-width bitfield extract. The first word wraps within the tile.
template <int Rate, int Phase, int Index>
inline I neon_codes(const uint32_t *base, const uint32_t *previous) {
    constexpr int end = Phase + (Index + 1) * Rate;
    constexpr int word = (end - 1) / 32;
    constexpr int shift = 32 * (word + 1) - end;
    const auto lo = base + word * 32;
    const auto hi = word ? lo - 32 : previous;
    auto lookup = [&](int lane) {
        uint64_t bits = lo[lane];
        if constexpr (shift > 16)
            bits |= uint64_t(hi[lane]) << 32;
        return oldbook.entry[uint16_t(bits >> shift)];
    };
#if defined(TEST_PAIR)
    auto two = [&](int lane) {
        uint64_t v = uint32_t(lookup(lane)) | (uint64_t(lookup(lane+1)) << 32);
        asm("" : "+r"(v));
        return v;
    };
    return vreinterpretq_s8_u64(uint64x2_t{two(0), two(2)});
#else
    return vreinterpretq_s8_s32(int32x4_t{lookup(0), lookup(1), lookup(2), lookup(3)});
#endif
}

// Load a full activation vector once per four consecutive states. Keep
// each partial dot in integer lanes until all 64 weights have contributed.
template <int Rate, int Phase, bool Fill, size_t... J>
inline __attribute__((always_inline)) lanes::Vec neon_one(const uint32_t *base, const uint32_t *previous,
                                      const n2::Activation &a, I *dest, std::index_sequence<J...>) {
    int32x4_t low = vdupq_n_s32(0), high = low;
    auto part = [&](auto index) {
        constexpr int j = decltype(index)::value;
        auto w = neon_codes<Rate, Phase, j>(base, previous);
        if constexpr (Fill)
            dest[j] = w;
        auto &acc = (j & 1) ? high : low;
        auto v = vreinterpretq_s8_s32(vld1q_s32(a.x + (j & ~3)));
        acc = vdotq_laneq_s32(acc, w, v, j & 3);
    };
    (part(std::integral_constant<int, J>{}), ...);
    return packed::convert(vaddq_s32(low, high));
}

template <int Rate, bool Fill>
static void neon_single(const uint32_t *words, int nt, const float *scale, int first, int last, const Work &w) {
    constexpr int nw = (144 * Rate + 31) / 32;
    for (int r = first; r < last; r += 4) {
        auto sum = vdupq_n_f32(0.f);
        auto tile = words + (r / 32) * nt * nw * 32 + r % 32;
        for (int j = 0; j < nt; ++j, tile += nw * 32) {
#pragma clang loop unroll(disable)
            for (int b = 0; b < 9; ++b) {
                const int start = (Rate & 1) + b * Rate, word = start / 2;
                const int g = 9 * j + b;
                const auto &a = w.list[0].input[g];
                auto src = tile + word * 32, prev = tile + (word ? word - 1 : nw - 1) * 32;
                I *cache = Fill ? w.stored + (size_t(r / 4) * 9 * nt + g) * 16 : nullptr;
                auto seq = std::make_index_sequence<16>{};
                auto dot = (start & 1) ? neon_one<Rate, 16, Fill>(src, prev, a, cache, seq)
                                       : neon_one<Rate, 0, Fill>(src, prev, a, cache, seq);
                sum = vfmaq_n_f32(sum, dot, a.d);
            }
        }
        vst1q_f32(w.list[0].output + r, vmulq_f32(sum, vld1q_f32(scale + r)));
    }
}

// On a hit the input is shared across two independent sets of four rows.
// The layout is unchanged, including for entries filled during prefill.
template <int N>
static void neon_cached(int nt, const float *scale, int first, int last, const Work &w) {
    const int groups = nt * 9;
    for (int r = first; r < last; r += 8) {
        const auto src = w.stored + (r / 4) * groups * 16;
        float32x4_t lo[N] = {}, hi[N] = {};
        for (int g = 0; g < groups; ++g) {
#pragma clang loop unroll(full)
            for (int t = 0; t < N; ++t) {
                const auto &a = w.list[t].input[g];
                auto v = packed::dot<16>(src + g * 16, a.x, 0);
                auto u = packed::dot<16>(src + (groups + g) * 16, a.x, 0);
                lo[t] = vfmaq_n_f32(lo[t], v, a.d);
                hi[t] = vfmaq_n_f32(hi[t], u, a.d);
            }
        }
        for (int t = 0; t < N; ++t) {
            vst1q_f32(w.list[t].output + r, vmulq_f32(lo[t], vld1q_f32(scale + r)));
            vst1q_f32(w.list[t].output + r + 4, vmulq_f32(hi[t], vld1q_f32(scale + r + 4)));
        }
    }
}
