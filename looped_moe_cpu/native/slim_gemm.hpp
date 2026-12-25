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
    void set(const float *p) { d = packed::half(packed::pack<32>(p, v, fix)); }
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
