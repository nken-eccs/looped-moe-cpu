// Standalone, single-worker timings for the same shapes as the native engine.
// Uses deterministic synthetic weights. No model download or network access.
#include "../looped_moe_cpu/native/n2.cpp"
#include "../looped_moe_cpu/native/n2gemm.cpp"
#include <chrono>
#include <random>

static std::mt19937 rng(91273);

using Tick = std::chrono::steady_clock;
template <class F> static double measure(F f, int rounds = 7) {
    auto timed = [&](int reps) {
        const auto begin = Tick::now();
        for (int i = 0; i < reps; i++) {
            f();
            asm volatile("" ::: "memory");
        }
        return std::chrono::duration<double, std::micro>(Tick::now() - begin).count() / reps;
    };
    double one = timed(1);
    int repeats = std::max(1, std::min(128, int(8000 / std::max(1., one))));
    std::vector<double> samples(rounds);
    for (auto &sample : samples)
        sample = timed(repeats);
    std::sort(samples.begin(), samples.end());
    return samples[rounds / 2];
}

template <int N> static void timed_q8() {
    constexpr int rows = 2304, nb = 72;
    std::vector<Input> in(nb * N);
    std::vector<Slab> s(nb * rows / Rows);
    std::vector<float> out(rows * N);
    for (auto &slab : s) {
        for (auto &a : slab.w)
            for (size_t j = 0; j < sizeof(a); ++j)
                reinterpret_cast<unsigned char *>(&a)[j] = rng();
        slab.d = lanes::broadcast(.001f);
    }
    for (auto &a : in) {
        float x[32];
        for (auto &v : x)
            v = float(int(rng() % 255) - 127);
        a.set(x);
    }
    double us = measure([&] {
        for (int r = 0; r < rows / Rows; r++) {
#if defined(LOOPED_NEON)
            if constexpr (N <= 2) {
                block_pair<N>(&s[r * nb], in.data(), N, nb, out.data() + r * Rows, rows);
                ++r;
                continue;
            }
#endif
            block<N>(&s[r * nb], in.data(), N, nb, out.data() + r * Rows, rows, Rows);
        }
        asm volatile("" : : "r"(out.data()) : "memory");
    });
    std::printf("BENCH q8-%d %.2f us\n", N, us);
}

static void timed_experts(int rate, int count) {
    constexpr int rows = 2304, nt = 4, groups = nt * 9;
    const int nw = (144 * rate + 31) / 32;
    std::vector<uint32_t> words(rows * nt * nw);
    for (auto &v : words)
        v = rng();
    alignas(64) static fast::I cache[rows * groups * 16 / Rows];
    std::vector<n2::Activation> inputs(count * groups);
    std::vector<float> out(count * rows), scales(rows, .001f);
    fast::Work w;
    w.count = count;
    w.stored = cache;
    for (int i = 0; i < count; i++)
        w.list[i] = {inputs.data() + i * groups, out.data() + i * rows};
    for (auto &a : inputs) {
        float values[64];
        for (auto &v : values)
            v = float(int(rng() % 2001) - 1000);
        a.d = packed::pack<64>(values, a.x, a.bias);
    }
    for (int mode : {2, 1, 0}) {
        if (rate != 6 && mode != 2)
            continue;
        w.fill = mode == 1;
        auto fn = mode == 0 ? (count == 1 ? fast::product<0, true> : fast::product<0, false>)
                            : (count == 1 ? fast::product<2, true> : fast::product<2, false>);
        double us = measure([&] {
            fn(words.data(), rate, nt, scales.data(), 0, rows, w);
            asm volatile("" : : "r"(out.data()) : "memory");
        });
        std::printf("BENCH %s%d-%d %.2f us\n",
                    mode == 2 ? "unpack"
                    : mode    ? "fill"
                              : "cached",
                    rate, count, us);
    }
}
int main() {
    int8_t book[4096];
    for (auto &x : book)
        x = int(rng() % 255) - 127;
    fast::oldbook.prepare(book);
    for (int rate : {4, 5, 6, 7, 8})
        timed_experts(rate, 1);
    for (int count : {2, 3, 8})
        timed_experts(6, count);
    timed_q8<1>();
    timed_q8<2>();
    timed_q8<3>();
    timed_q8<5>();
    timed_q8<8>();
    return 0;
}
