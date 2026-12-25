// Standalone, single-worker timings for the same shapes as the native engine.
// Uses deterministic synthetic weights. No model download or network access.
#include "../looped_moe_cpu/native/n2.cpp"
#include "../looped_moe_cpu/native/n2gemm.cpp"
#include <chrono>
#include <random>

static std::mt19937 rng(91273);

using Tick = std::chrono::steady_clock;
template <class F, class G> static double paired(F f, G g) {
    auto timed=[&](auto fn, int count){
        auto start=Tick::now();
        for(int i=0; i<count;i++){
            fn(); asm volatile("":::"memory");
        }
        return std::chrono::duration<double,std::micro>(Tick::now()-start).count()/count;
    };
    timed(f,1); timed(g,1);
    int reps=std::max(1,std::min(100,int(3000/timed(f,1))));
    std::vector<double> x,y,z;
    for(int i=0;i<33;i++){
        double a,b;
        if(i%2) {a=timed(f,reps);b=timed(g,reps);}
        else {b=timed(g,reps);a=timed(f,reps);}
        x.push_back(a);y.push_back(b);z.push_back(b/a);
    }
    std::sort(x.begin(),x.end());std::sort(y.begin(),y.end());std::sort(z.begin(),z.end());
    std::printf("MEASURE %0.4f min %.4f p25 %.4f p75 %.4f med %.4f actual %.2f %.2f ",z[16],y[1]/x[1],z[8],z[24],y[16]/x[16],x[16],y[16]);
    return z[16];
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
    double us = paired([&] {
        for (int r = 0; r < rows / Rows; r++)
            block<N>(&s[r * nb], in.data(), N, nb, out.data() + r * Rows, rows, Rows);
        asm volatile("" : : "r"(out.data()) : "memory");
    },[&] {
        for (int r = 0; r < rows / Rows; r+=2)
            block_pair<N>(&s[r * nb], in.data(), N, nb, out.data() + r * Rows, rows);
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
        if ((rate != 6 && mode == 0) || (count > 1 && mode != 0))
            continue;
        w.fill = mode == 1;
        auto fn = mode == 0 ? (count == 1 ? fast::product<0, true> : fast::product<0, false>)
                            : (count == 1 ? fast::product<2, true> : fast::product<2, false>);
        auto alt = mode == 0 ? (count == 1 ? fast::reference<0,true> : fast::reference<0,false>)
                             : (count == 1 ? fast::reference<2,true> : fast::reference<2,false>);
        double us = paired([&] {
            alt(words.data(),rate,nt,scales.data(),0,rows,w);
            asm volatile("" : : "r"(out.data()) : "memory");
        },[&] {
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
    timed_q8<4>();
    timed_q8<5>();
    timed_q8<8>();
    return 0;
}
