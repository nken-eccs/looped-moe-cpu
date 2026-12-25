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

template <int n> static void check_dense() {
    constexpr int nb = 9, rows = Rows + 2, stride = nb * 34;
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
#if defined(LOOPED_NEON)
    if constexpr (n <= 2) {
        // The second slab has repeated padding rows. Compare every lane
        // with the original kernel, including a non-unit output stride.
        constexpr int pitch = 2 * Rows + 3;
        float expected[n * pitch] = {}, got[n * pitch] = {};
        block<n>(slabs, in, n, nb, expected, pitch, Rows);
        block<n>(slabs + nb, in, n, nb, expected + Rows, pitch, Rows);
        block_pair<n>(slabs, in, n, nb, got, pitch);
        check(!std::memcmp(expected, got, sizeof got), "paired Q8 row groups");
    }
    float streamed[n * rows + 1] = {};
    streamed[n * rows] = 123.f;
    stream_q8<n>(src, stride, in, nb, streamed, rows, Rows);
    stream_q8<n>(src + Rows * stride, stride, in, nb, streamed + Rows, rows, 2);
    check(!std::memcmp(streamed, out, sizeof out), "streaming vocabulary head");
#endif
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

template <int nt> static void check_experts(int rate, int count) {
    constexpr int rows = 64, groups = nt * 9;
    const int nw = (144 * rate + 31) / 32;
    int8_t book[4096];
    for (auto &x : book)
        x = int(rng() % 255) - 127;
    fast::oldbook.prepare(book);
    std::vector<uint32_t> words(rows * nt * nw);
    for (auto &v : words)
        v = rng();
    alignas(64) fast::I cache[rows * groups * 16 / Rows];
    n2::Activation inputs[5][groups];
    float out[5][rows], expected[5][rows], scales[rows];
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
#include "ggml-cpu.h"

// Exercise the actual team barriers, row scheduler, Auto/NEON choice and
// mixed SME+NEON tail, independent of which implementation wins on this CPU.
static void check_sme_team() {
    constexpr int n = 35, rows = 1031, nb = 72, threads = 3;
    std::vector<float> x(n * nb * 32), ref(rows * n), got(rows * n);
    std::vector<int8_t> bytes(rows * nb * 34);
    for (auto &v : x)
        v = float(int(rng() % 3000) - 1500) / 600.f;
    for (auto &v : bytes)
        v = int(rng() % 256) - 128;
    for (int i = 0; i < rows * nb; i++) {
        const uint16_t scale = i % 2 ? 0xb128 : 0x2424;
        std::memcpy(bytes.data() + i * 34, &scale, 2);
    }
    auto ctx = ggml_init({1 << 20, nullptr, true});
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, nb * 32, rows);
    auto a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb * 32, n);
    auto y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, n);
    w->data = bytes.data();
    a->data = x.data();
    y->src[0] = w;
    y->src[1] = a;
    auto opts = ggml_threadpool_params_default(threads);
    auto pool = ggml_threadpool_new(&opts);
    struct Job {
        ggml_threadpool *pool;
        ggml_tensor *y;
    } job{pool, y};
    auto run = [](ggml_tensor *, const ggml_tensor *, int id, int nth, void *data) {
        auto &j = *static_cast<Job *>(data);
        const ggml_compute_params p{id, nth, 0, nullptr, j.pool, false};
        check(n2_gemm(&p, j.y), "Q8 team dispatch");
    };
    auto dummy = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    float scratch = 0;
    dummy->data = &scratch;
    auto op = ggml_map_custom1_inplace(ctx, dummy, run, GGML_N_TASKS_MAX, &job);
    auto graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, op);
    auto plan = ggml_graph_plan(graph, threads, pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    n2_gemm_config(1);
    for (int pass = 0; pass < 3; pass++) {
        auto &choice = panels.choices[1];
        if (pass == 2)
            choice.use = true;
        std::fill(got.begin(), got.end(), 123.f);
        y->data = pass ? got.data() : ref.data();
        check(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "Q8 team graph");
        if (pass) {
            check(choice.measured && !panels.mismatch.load(), "SME calibration");
            check(!std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)), "Q8 mixed tail");
        }
    }
    n2_gemm_config(0);
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    std::puts("PASS: three CPU workers, 35 tokens, 1031 rows, NEON, calibration and mixed tails");
}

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
    check_sme_team();
    std::puts("PASS: 24 SME projection shapes, exact NEON results and untouched tails");
}
#endif

#if defined(N2_EXPERT_TEAM) && defined(LOOPED_NEON)
// Fill cache lines with a different tile size from the one that reads
// them. This also covers the all-hit case on Macs with little physical RAM.
static void check_expert_rows() {
    constexpr int n = 5, nt = 2, rows = fast::D, groups = 9 * nt;
    auto &bank = fast::bank;
    bank.direct = true;
    bank.nactive = n;
    int32_t index[n * 2];
    std::vector<uint32_t> words;
    std::vector<float> scales(rows * n), output(rows * n * 3);
    alignas(64) static fast::I storage[n][rows / 4 * groups * 16];
    n2::Activation inputs[3][groups];
    for (auto &x : inputs)
        for (auto &a : x) {
            for (auto &v : a.x)
                v = int(rng());
            a.bias = 0;
            a.d = 0.125f;
        }
    for (auto &v : scales)
        v = (rng() % 100 + 1) / 100.f;
    for (int i = 0; i < n; ++i) {
        int rate = i + 4;
        index[2 * i] = int(words.size());
        index[2 * i + 1] = rate;
        words.resize(words.size() + rows * nt * ((144 * rate + 31) / 32));
        bank.active[i] = i;
        fast::Work &w = bank.task[i];
        w.stored = storage[i];
        w.count = 1 + i % 3;
        for (int t = 0; t < w.count; ++t)
            w.list[t] = {inputs[t], output.data() + (i * 3 + t) * rows};
    }
    for (auto &v : words)
        v = rng();
    auto run = [&](bool share, bool fill) {
        std::fill(output.begin(), output.end(), 0.f);
        for (int i = 0; i < n; ++i)
            bank.task[i].fill = fill;
        int tile = share ? 6 : 24;
        int per = (rows / 16) / tile;
        fast::ExpertRows task{index, words.data(), scales.data(), nt, tile, per, n * per};
        bank.ticket.store(1);
        if (share)
            bank.helpers.publish(task);
        task.drain(0);
        if (share)
            bank.helpers.finish();
    };
    run(false, true);
    auto reference = output;
    std::memset(storage, 0, sizeof storage);
    bank.helpers.reset(2);
    check(bank.helpers.enabled(), "helper startup");
    run(true, true);
    check(!std::memcmp(output.data(), reference.data(), output.size() * sizeof(float)), "shared fill");
    for (bool shared : {false, true}) {
        run(shared, false);
        check(!std::memcmp(output.data(), reference.data(), output.size() * sizeof(float)), "cached team");
    }
    bank.helpers.reset(0);
    bank.nactive = 0;
    std::puts("PASS: shared Trellis fills and reads for rates 4-8");
}
#endif

int main() {
#if defined(LOOPED_SME)
    check_sme();
#endif
    check_pack<32>();
    check_pack<64>();
    check_dense<1>();
    check_dense<2>();
    check_dense<3>();
    check_dense<4>();
    check_dense<5>();
#if defined(LOOPED_NEON)
    fast::bank.compact = true;
    for (int rate = 4; rate <= 8; ++rate)
        check_experts<4>(rate, 1);
    fast::bank.compact = false;
    fast::bank.single_all_hits = true;
    for (int rate = 4; rate <= 8; ++rate) {
        check_experts<2>(rate, 1);
        check_experts<4>(rate, 1);
    }
    fast::bank.single_all_hits = false;
#endif
    for (int rate = 4; rate <= 8; rate++)
        for (int count : {1, 2, 3, 4, 5}) {
            check_experts<2>(rate, count);
            check_experts<4>(rate, count);
        }
#if defined(N2_EXPERT_TEAM) && defined(LOOPED_NEON)
    check_expert_rows();
#endif
    std::puts("PASS: activation packing, Q8 tails, signed extremes, Trellis rates 4-8 and cache reuse");
    return 0;
}
