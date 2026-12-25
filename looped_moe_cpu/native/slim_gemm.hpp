// A slab is exactly one cache stream of 32 Q8_0 bytes and one FP32
// scale per output row. Tail rows replicate the final valid row on read.
using I = packed::Bytes;
constexpr int Rows = lanes::width;
struct Slab {
    I w[8];
    lanes::Vec d;
};
struct Input {
    int v[8], fix;
    float d;
    void set(const float *p) {
        d = packed::half(packed::pack<32>(p, v, fix));
    }
};
static_assert(sizeof(Slab) == Rows * 36);
void transpose(const char *w, int stride, Slab *dest, int nb, int first, int last, int rows) {
    for (int r = first; r < last; r++) {
        for (int k = 0; k < nb; k++) {
            Slab &s = dest[r * nb + k];
            float scales[Rows];
            uint32_t words[8][Rows];
            for (int row = 0; row < Rows; row++) {
                auto p = w + size_t(std::min(r * Rows + row, rows - 1)) * stride + k * 34;
                scales[row] = packed::read_half(p);
                for (int j = 0; j < 8; j++) {
                    uint32_t x;
                    std::memcpy(&x, p + 2 + j * 4, 4);
                    words[j][row] = x ^ (packed::center ? 0x80808080u : 0u);
                }
            }
            s.d = lanes::read(scales);
            std::memcpy(s.w, words, sizeof(words));
        }
    }
}
template <int N>
inline void block(const Slab *__restrict s, const Input *__restrict a, int step, int nb,
                  float *__restrict out, int stride, int valid) {
    lanes::Vec sum[N] = {};
    for (int k = 0; k < nb; k++, a += step) {
#if defined(LOOPED_NEON)
#pragma clang loop unroll(full)
        for (int i = 0; i < N; i++) {
            auto dot = packed::dot<8>(s[k].w, a[i].v, 0);
            auto d = s[k].d * lanes::broadcast(a[i].d);
            sum[i] = lanes::multiply_add(d, dot, sum[i]);
        }
#else
        packed::Acc tmp[N];
        for (int i = 0; i < N; i++)
            tmp[i] = packed::start(a[i].fix);
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            auto weight = s[k].w[j];
            for (int i = 0; i < N; i++)
                tmp[i] = packed::mac(tmp[i], weight, a[i].v[j]);
        }
        for (int i = 0; i < N; i++) {
            auto d = s[k].d * lanes::broadcast(a[i].d);
            sum[i] = lanes::multiply_add(d, packed::convert(tmp[i]), sum[i]);
        }
#endif
    }
    for (int i = 0; i < N; i++) {
        if (valid == Rows)
            lanes::write(out + i * stride, sum[i]);
        else
            std::memcpy(out + i * stride, &sum[i], valid * sizeof(float));
    }
}

#if defined(LOOPED_NEON)

// Process two slabs together so both dot products can reuse each
// 32-byte input while the independent scale chains are in flight.
template <int N>
inline void block_pair(const Slab *__restrict s, const Input *__restrict a, int step, int nb,
                       float *__restrict out, int stride) {
    float32x4_t lo[N] = {}, hi[N] = {};
    auto other = s + nb;
    for (int k = 0; k < nb; ++k, a += step) {
#pragma clang loop unroll(full)
        for (int i = 0; i < N; ++i) {
            auto x = packed::dot<8>(s[k].w, a[i].v, 0);
            auto y = packed::dot<8>(other[k].w, a[i].v, 0);
            lo[i] = vfmaq_f32(lo[i], vmulq_n_f32(s[k].d, a[i].d), x);
            hi[i] = vfmaq_f32(hi[i], vmulq_n_f32(other[k].d, a[i].d), y);
        }
    }
    for (int i = 0; i < N; ++i) {
        vst1q_f32(out + i * stride, lo[i]);
        vst1q_f32(out + i * stride + 4, hi[i]);
    }
}

// The output head alone occupies 494.5 MiB after transposition. Without
// an expert cache, stream its original 34-byte blocks directly. The four
// integer lanes are summed before scaling, with no intermediate rounding.
template <int N>
inline void stream_q8(const char *src, size_t pitch, const Input *a, int nb, float *dest, int stride,
                      int valid) {
    const char *row[4];
    for (int r = 0; r < 4; ++r)
        row[r] = src + pitch * std::min(r, valid - 1);
    float32x4_t sum[N] = {};
    for (int k = 0; k < nb; ++k, a += N) {
        int8x16_t w0[4], w1[4];
        uint16_t scales[4];
        for (int r = 0; r < 4; ++r) {
            auto p = row[r] + 34 * k;
            std::memcpy(&scales[r], p, 2);
            w0[r] = vld1q_s8(reinterpret_cast<const int8_t *>(p + 2));
            w1[r] = vld1q_s8(reinterpret_cast<const int8_t *>(p + 18));
        }
        auto d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(scales)));
        for (int t = 0; t < N; t++) {
            auto lo = vreinterpretq_s8_s32(vld1q_s32(a[t].v));
            auto hi = vreinterpretq_s8_s32(vld1q_s32(a[t].v + 4));
            int32x4_t partial[4];
            for (int r = 0; r < 4; r++) {
                auto x = vdotq_s32(vdupq_n_s32(0), w0[r], lo);
                partial[r] = vdotq_s32(x, w1[r], hi);
            }
            auto dot = vpaddq_s32(vpaddq_s32(partial[0], partial[1]), vpaddq_s32(partial[2], partial[3]));
            sum[t] = vfmaq_f32(sum[t], vmulq_n_f32(d, a[t].d), vcvtq_f32_s32(dot));
        }
    }
    for (int t = 0; t < N; ++t)
        std::memcpy(dest + t * stride, &sum[t], valid * sizeof(float));
}
#endif
