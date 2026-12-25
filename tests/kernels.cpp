// Compile the internal kernels in a separate test executable. No checkpoints
// or CPU feature probing needed. Reference code never uses SIMD dot products.
#include "../looped_moe_cpu/native/n2.cpp"
#include "../looped_moe_cpu/native/n2gemm.cpp"
#include <random>

static std::mt19937 rng(91273);
static void check(bool ok, const char *stage) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", stage);
        std::exit(1);
    }
}

template <int N> static void check_pack() {
    for (int iter = 0; iter < 128; ++iter) {
        float src[N], peak = 0;
        int words[N / 4], bias, sum = 0;
        for (float &x : src) {
            x = iter ? float(int(rng() % 509) - 254) * 0.5f : 0.f;
            peak = std::max(peak, std::abs(x));
        }
        const float scale = packed::pack<N>(src, words, bias);
        check(scale == peak / 127.f, "activation scale");
        for (int j = 0; j < N; ++j) {
            int a = int(std::nearbyint(src[j] * (peak ? 127.f / peak : 0.f)));
            check(reinterpret_cast<const int8_t *>(words)[j] == a, "activation rounding");
            sum += a;
        }
        check(bias == -packed::center * sum, "unsigned dot correction");
    }
}

static void check_dense() {
    constexpr int n = 3, nb = 9, rows = Rows + 2, stride = nb * 34;
    char src[rows * stride];
    Input in[nb * n];
    Slab slabs[2 * nb];
    float out[n * rows + 1] = {};
    out[n * rows] = 123.f;
    for (int j = 0; j < rows * nb; j++) {
        char *p = src + j * 34;
        const uint16_t scale = j % 2 ? 0xb800 : 0x3400;
        std::memcpy(p, &scale, 2);
        for (int i = 0; i < 32; ++i)
            p[i + 2] = char(j < nb ? -128 : int(rng() % 256) - 128);
    }
    for (int j = 0; j < nb * n; ++j) {
        float values[32];
        for (float &v : values)
            v = j % n == 0 ? -127.f : j % n == 1 ? 127.f : float(int(rng() % 255) - 127);
        in[j].set(values);
    }
    transpose(src, stride, slabs, nb, 0, 2, rows);
    block<n>(slabs, in, n, nb, out, rows, Rows);
    block<n>(slabs + nb, in, n, nb, out + Rows, rows, 2);
    check(out[n * rows] == 123.f, "vocabulary tail write");
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            float sum = 0;
            for (int k = 0; k < nb; ++k) {
                auto w = reinterpret_cast<const int8_t *>(src + r * stride + k * 34 + 2);
                const auto &a = in[k * n + i];
                int dot = 0;
                for (int j = 0; j < 32; ++j)
                    dot += w[j] * reinterpret_cast<const int8_t *>(a.v)[j];
                sum = std::fma(float(dot), a.d * ((r * nb + k) % 2 ? -.5f : .25f), sum);
            }
            check(out[i * rows + r] == sum, "Q8 projection");
        }
    }
}

// Independent circular bit reader for all five Trellis rates, including
// windows spanning the first and last words of each tile.
static int state_at(const uint32_t *tile, int row, int rate, int j) {
    const int bits = ((144 * rate + 31) / 32) * 32;
    const int end = bits - (143 - j) * rate;
    int state = 0;
    for (int b = end - 16; b < end; ++b) {
        const int bit = (b + bits) % bits;
        state = (state << 1) | ((tile[bit / 32 * 32 + row] >> (31 - bit % 32)) & 1);
    }
    return state;
}

static void check_experts(int rate, int count) {
    constexpr int nt = 2, rows = 64, groups = nt * 9;
    const int nw = (144 * rate + 31) / 32;
    int8_t book[4096];
    for (auto &x : book)
        x = int(rng() % 255) - 127;
    fast::oldbook.prepare(book);
    std::vector<uint32_t> words(rows * nt * nw);
    for (auto &v : words)
        v = rng();
    alignas(64) fast::I cache[rows * groups * 16 / Rows];
    n2::Activation inputs[3][groups];
    float out[3][rows], expected[3][rows], scales[rows];
    fast::Work w;
    w.count = count;
    w.stored = cache;
    for (int r = 0; r < rows; r++)
        scales[r] = (r + 1) / 75.f;
    for (int i = 0; i < count; ++i) {
        w.list[i] = {inputs[i], out[i]};
        for (auto &a : inputs[i]) {
            float values[64];
            for (float &v : values)
                v = float(int(rng() % 2001) - 1000);
            a.d = packed::pack<64>(values, a.x, a.bias);
        }
        for (int r = 0; r < rows; r++) {
            float sum = 0.f;
            for (int g = 0; g < groups; g++) {
                const auto *tile = words.data() + ((r / 32) * nt + g / 9) * nw * 32;
                const auto &a = inputs[i][g];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    unsigned v = state_at(tile, r % 32, rate, (g % 9) * 16 + j);
                    v = ((v ^ (v >> 8)) * 0x88B5u) & 65535;
                    v = ((v ^ (v >> 7)) * 0xDB2Du) & 65535;
                    v ^= v >> 9;
                    for (int k = 0; k < 4; ++k) {
                        int weight = book[(v & 1023) * 4 + ((k + (v >> 14)) & 3)];
                        if (v & (1u << (10 + k)))
                            weight = -weight;
                        dot += weight * reinterpret_cast<const int8_t *>(a.x)[4 * j + k];
                    }
                }
                sum = std::fma(float(dot), a.d, sum);
            }
            expected[i][r] = sum * scales[r];
        }
    }
    for (int mode : {2, 1, 0}) {
        std::memset(out, 0, sizeof out);
        w.fill = mode == 1;
        auto fn = mode == 0 ? (count == 1 ? fast::product<0, true> : fast::product<0, false>)
                            : (count == 1 ? fast::product<2, true> : fast::product<2, false>);
        fn(words.data(), rate, nt, scales, 0, rows, w);
        check(!std::memcmp(out, expected, count * rows * sizeof(float)), "Trellis projection or cache");
    }
}

#if defined(LOOPED_SME)
static void check_sme() {
    panels.reset(true);
    if (!panels.supported) {
        std::puts("SME unavailable. Keeping NEON.");
        return;
    }
    for (int n : {16, 19, 32, 63, 64, 128}) {
        for (int nb : {32, 72, 96, 144}) {
            std::vector<Input> a(nb * n);
            std::vector<Slab> w(4 * nb);
            std::vector<float> ref(n * 21, -7.f), got(n * 21, -7.f);
            for (auto &slab : w) {
                for (auto &col : slab.w)
                    for (int j = 0; j < 16; j++)
                        ((int8_t *)&col)[j] = int(rng() % 256) - 128;
                for (int i = 0; i < 4; i++)
                    slab.d[i] = float(int(rng() % 2001) - 1000) / 813.f;
            }
            for (auto &v : a) {
                float src[32];
                for (auto &x : src)
                    x = float(int(rng() % 8193) - 4096) / 863.f;
                v.set(src);
            }
            for (int t = 0; t < 3; ++t)
                panels.pack_inputs(a.data(), n, nb, t, 3);
            for (int r = 0; r < 4; r++)
                for (int t = 0; t < n / 16 * 16; t += 8)
                    block<8>(w.data() + r * nb, a.data() + t, n, nb, ref.data() + 21 * t + 4 * r, 21, 4);
            bool executed = panels.multiply(2, w.data(), nb, n, got.data(), 21);
            if (!executed) {
                check(std::all_of(got.begin(), got.end(), [](float x) { return x == -7.f; }),
                      "non-512-bit SME fallback");
                std::puts("SME streaming width differs from 512 bits. Keeping NEON.");
                return;
            }
            check(!std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)),
                  "SME vs NEON, strides and tails");
        }
    }
    std::puts("PASS: 24 SME projection shapes, exact NEON results and untouched tails");
}
#endif

int main() {
#if defined(LOOPED_SME)
    check_sme();
#endif
    check_pack<32>();
    check_pack<64>();
    check_dense();
    for (int rate = 4; rate <= 8; rate++)
        for (int count : {1, 2, 3})
            check_experts(rate, count);
    std::puts("PASS: activation packing, Q8 tails, signed extremes, Trellis rates 4-8 and cache reuse");
    return 0;
}
