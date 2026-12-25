// Three Apple CPU workers, one token, eight experts, both matrix widths.
// Build from the workflow with a v0.3.0 slim_experts.hpp in the include path.
#include "../looped_moe_cpu/native/n2.cpp"
#include <chrono>
#include <dispatch/dispatch.h>
#include <random>
namespace fast {
namespace prior {
#define run_product prior_run_product
#include "baseline.hpp"
#undef run_product
}
} // namespace fast
struct Matrix {
    fast::Work w{};
    std::vector<uint32_t> data;
    std::vector<float> scale, out;
    std::vector<n2::Activation> x;
    std::vector<int8_t> cache;
    int nt, rate;
    void init(std::mt19937 &gen, int width, int r) {
        nt = width;
        rate = r;
        data.resize(fast::D * nt * ((144 * rate + 31) / 32));
        scale.resize(fast::D);
        out.resize(fast::D);
        x.resize(nt * 9);
        cache.resize(size_t(fast::D) * nt * 576);
        for (auto &i : data)
            i = gen();
        for (auto &i : scale)
            i = (1 + gen() % 200) * 0.001f;
        for (auto &i : x) {
            for (auto &q : i.x)
                q = gen();
            i.d = (gen() % 100 + 1) * 0.001f;
            i.bias = 0;
        }
        w.count = 1;
        w.list[0] = {x.data(), out.data()};
        w.stored = reinterpret_cast<fast::I *>(cache.data());
        w.fill = true;
        fast::prior::product<2, true>(data.data(), rate, nt, scale.data(), 0, fast::D, w);
    }
};
struct Team {
    Matrix weights[2][8];
    std::atomic<int> next{0};
    int width = 0, miss = 0, fill = 0;
    template <bool Old> static void worker(void *ctx, size_t id) {
        Team &self = *static_cast<Team *>(ctx);
        for (int j = int(id); j < 8 * 12; j = self.next.fetch_add(1, std::memory_order_relaxed)) {
            int e = j / 12;
            int row = (j % 12) * 192;
            auto &m = self.weights[self.width][e];
            auto op = Old ? (e < self.miss ? fast::prior::product<2, true> : fast::prior::product<0, true>)
                          : (e < self.miss ? fast::product<2, true> : fast::product<0, true>);
            op(m.data.data(), m.rate, m.nt, m.scale.data(), row, row + 192, m.w);
        }
    }
    template <bool Old> double once() {
        auto start = std::chrono::steady_clock::now();
        for (width = 0; width < 2; width++) {
            next.store(3);
            dispatch_apply_f(3, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), this, worker<Old>);
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    std::vector<float> result() {
        std::vector<float> out;
        for (auto &bank : weights)
            for (auto &m : bank)
                out.insert(out.end(), m.out.begin(), m.out.end());
        return out;
    }
    void compare(int hits, int fills) {
        miss = 8 - hits;
        fast::bank.single_all_hits = hits == 8;
        fill = fills;
        for (auto &bank : weights)
            for (int i = 0; i < 8; i++)
                bank[i].w.fill = i < fill;
        once<true>();
        auto ref = result();
        once<false>();
        auto got = result();
        if (std::memcmp(ref.data(), got.data(), ref.size() * 4))
            std::abort();
        for (int i = 0; i < 101; i++) {
            double a, b;
            if (i % 2) {
                a = once<true>();
                b = once<false>();
            } else {
                b = once<false>();
                a = once<true>();
            }
            std::printf("MIX %d %d %d %.3f %.3f\n", hits, fills, i, a, b);
        }
        std::puts("PASS: all expert rows match");
    }
};
int main() {
    std::mt19937 gen(53);
    int8_t codes[4096];
    for (auto &v : codes)
        v = int(gen() % 255) - 127;
    fast::oldbook.prepare(codes);
    Team team;
    int rates[8] = {6, 4, 7, 5, 8, 4, 4, 6};
    for (int i = 0; i < 8; i++) {
        team.weights[0][i].init(gen, 4, rates[i]);
        team.weights[1][i].init(gen, 2, rates[i]);
    }
    team.compare(5, 1);
    team.compare(7, 0);
    team.compare(8, 0);
}
