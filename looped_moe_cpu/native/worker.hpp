#pragma once
#include "core.hpp"
namespace n2cpu {
// Each of the workers follows the same straight-line program and uses the same
// offsets in the shared arena. Each kernel writes disjoint ranges of its output.
struct Worker {
    Engine &e;
    P p;
    int id, nth, n, pos, visit = -1;
    size_t offset = 0;
    Worker(Engine &engine, int count, int start, int index, int workers)
        : e(engine), id(index), nth(workers), n(count), pos(start) {
        p = {id, nth, e.workspace.size, e.workspace.data, e.team, false};
    }
    void sync() {
#ifdef _OPENMP
#pragma omp barrier
#else
        ggml_barrier(e.team);
#endif
    }
    template <typename U = float> U *alloc(size_t count) {
        size_t bytes = (count * sizeof(U) + 63) & ~size_t(63);
        U *r = (U *)((char *)e.scratch.data + offset);
        offset += bytes;
        if (offset > Engine::ArenaBytes)
            std::abort();
        return r;
    }
    float *rows(int dim) { return alloc(size_t(n) * dim); }
    void probe(const char *tag, const void *a, int count) {
        if (!e.test)
            return;
        if (!id) {
            const unsigned *v = (const unsigned *)a;
            unsigned long long ck = 0;
            for (int i = 0; i < count; i++)
                ck = ck * 65599 + v[i];
            fprintf(stderr, "%2d %-15s %8d %016llx %08x %08x %08x\n", visit, tag, count, ck, v[0], v[count / 2],
                    v[count - 1]);
        }
        sync();
    }
    void multiply(T *w, float *input, float *output, int count) {
        auto x = view(input, w->ne[0], count);
        auto dst = view(output, w->ne[1], count);
        dst.op = GGML_OP_MUL_MAT;
        dst.src[0] = w;
        dst.src[1] = &x;
#ifndef LOOPED_AVX512
        // The reference prompt GEMM uses a single 16-wide accumulator.
        // F32 control projections are small. Keep one row per work item.
        if (w->type == F32 && count > 1 && w->ne[1] % 4 == 0 && w->ne[0] % 16 == 0) {
            const int cols = w->ne[0], rows = w->ne[1];
            for (int i = id; i < count * rows; i += nth) {
                auto a = fp(w) + (i % rows) * cols;
                auto b = input + (i / rows) * cols;
                lanes::F z = lanes::zero();
                for (int j = 0; j < cols; j += 16)
                    z = lanes::madd(lanes::load(a+j), lanes::load(b+j), z);
                output[i] = lanes::reduce(z);
            }
            sync();
            return;
        }
#endif
        if (w->extra) {
            if (!ggml_cpu_extra_compute_forward(&p, &dst))
                std::abort();
        } else if (!n2_gemm(&p, &dst))
            ggml_compute_forward_mul_mat(&p, &dst);
        sync();
    }
    float *mm(T *w, float *input) {
        auto *r = rows(w->ne[1]);
        multiply(w, input, r, n);
        return r;
    }
    void sum(float *out, const float *a, const float *b, int count) {
        for (int i = count * id / nth; i < count * (id + 1) / nth; i++)
            out[i] = a[i] + b[i];
        sync();
    }
    void embedding(T *table, int ix, float *x) {
        const auto *b = (const char *)table->data + ix * table->nb[1];
        ggml_get_type_traits(table->type)->to_float(b, x, D);
    }
    float *norm(float *x, T *w, float eps = 1e-6f) {
        auto y = rows(D);
        for (int i = id; i < n; i += nth)
            normrow(y + i * D, x + i * D, D, fp(w), eps);
        sync();
        return y;
    }
    void project(float *x, T *w, float *out, int count, float cap) {
        const int width = w->ne[1];
        multiply(w, x, out, count);
        if (cap > 0) {
            const int chunks = (width + 15) / 16;
            for (int t = id * chunks * count / nth; t < (id + 1) * chunks * count / nth; t++) {
                int j = (t % chunks) * 16;
                auto v = out + width * (t / chunks) + j;
                if (j + 16 <= width)
                    lanes::store(v, capvec(lanes::load(v), cap));
                else
                    // The ten remaining vocabulary entries are scalar. Round
                    // once from FP64 regardless of the host's tanhf version.
                    for (int b = 0; b < width - j; b++)
                        v[b] = float(std::tanh(double(v[b] * (1.f / cap)))) * cap;
            }
            sync();
        }
    }
    // The normalized vectors for the earlier blocks persist across all uses.
    struct Stack {
        float *s[5] = {};
        int count = 0;
    };
    void mix(const Stack &saved, const float *current, T *queries, float **out) {
        const int q = queries->ne[1], k = saved.count + 1;
        auto mark = offset;
        float *fresh = rows(D);
        for (int i = id; i < n; i += nth)
            normrow(fresh + D * i, current + D * i, D);
        sync();
        for (int i = id; i < n * q; i += nth) {
            int t = i / q, j = i % q;
            const float *v[6];
            for (int b = 0; b < k - 1; b++)
                v[b] = saved.s[k - 2 - b] + D * t;
            v[k - 1] = fresh + D * t;
            float logits[6], coef[6];
            for (int b = 0; b < k; b++) {
                if (q > 1 && k == 4) {
                    // Four rows use a single vector accumulator in the CPU GEMM.
                    lanes::F z = lanes::zero();
                    for (int a = 0; a < D; a += 16)
                        z = lanes::madd(lanes::load(v[b] + a), lanes::load(fp(queries) + D * j + a),
                                            z);
                    logits[b] = lanes::reduce(z);
                } else
                    ggml_vec_dot_f32(D, logits + b, 0, v[b], 0, fp(queries) + D * j, 0, 1);
                logits[b] *= 1.f / 48.f;
            }
            const float mx = *std::max_element(logits, logits + k);
            const float inv = float(1. / ggml_vec_soft_max_f32(k, coef, logits, mx));
            for (int b = 0; b < k; b++)
                coef[b] *= inv;
            float *y = out[j] + D * t;
            for (int a = 0; a < D; a += 16) {
                lanes::F s = lanes::zero();
                // Four simultaneous message queries use the two-product
                // reduction. Other shapes use scalar fused accumulation.
                for (int b = 0; b < k; b++) {
                    auto c = lanes::splat(coef[b]), z = lanes::load(v[b] + a);
                    s = q == 4 ? lanes::add(s, lanes::mul(c, z)) : lanes::madd(c, z, s);
                }
                lanes::store(y + a, s);
            }
        }
        sync();
        offset = mark;
    }
    void control(Control &w, float *x, const float *msg) {
        auto mark = offset;
        float *z = rows(2 * D);
        for (int i = id; i < n * 2; i += nth)
            normrow(z + i * D, ((i & 1) ? msg : x) + (i / 2) * D, D);
        sync();
        float *small = mm(w.down, z);
        float *gain = mm(w.gain, small), *forget = mm(w.forget, small);
        for (int i = id * 16; i < n * D; i += nth * 16) {
            auto v = lanes::load(x + i);
            auto a = lanes::mul(v, lanes::tanh(lanes::load(forget + i)));
            auto b = lanes::mul(lanes::load(msg + i), lanes::tanh(lanes::load(gain + i)));
            lanes::store(x + i, lanes::add(lanes::sub(v, a), b));
        }
        sync();
        offset = mark;
    }
    // Retain a bounded history of pre-convolution inputs. A speculative block
    // writes ahead by <= 8 slots. Committing fewer tokens only changes pos.
    float *convolve(float *x, T *w, int base, float *dyn = nullptr) {
        int width = w->ne[1];
        float *r = rows(width);
        float *past = e.mem.state(visit) + base * History;
        const float norm = 1.f / sqrtf(dyn ? 9.f : 5.f);
        for (int i = (width / 16) * id / nth * 16; i < (width / 16) * (id + 1) / nth * 16; i += 16) {
            auto col = [&](int t) -> lanes::F {
                if (t < 0 && pos + t < 0)
                    return lanes::zero();
                auto addr = t < 0 ? past + ((pos + t) % History) * width : x + t * width;
                return lanes::load(addr + i);
            };
            auto a = col(-3), b = col(-2), c = col(-1);
            lanes::F weights[4];
            lanes::deinterleave(fp(w) + i * 4, weights);
            for (int t = 0; t < n; t++) {
                auto d = col(t);
                lanes::F v = lanes::mul(a, weights[0]);
                v = lanes::madd(b, weights[1], v);
                v = lanes::madd(c, weights[2], v);
                v = lanes::madd(d, weights[3], v);
                if (dyn) {
                    float *lag = dyn + t * 32 + (i / H) * 4;
                    v = lanes::add(v, lanes::mul(d, lanes::splat(lag[0])));
                    v = lanes::add(v, lanes::mul(c, lanes::splat(lag[1])));
                    v = lanes::add(v, lanes::mul(b, lanes::splat(lag[2])));
                    v = lanes::add(v, lanes::mul(a, lanes::splat(lag[3])));
                }
                lanes::store(r + t * width + i, lanes::mul(lanes::add(v, d), lanes::splat(norm)));
                if (t >= n - History)
                    lanes::store(past + ((pos + t) % History) * width + i, d);
                a = b;
                b = c;
                c = d;
            }
        }
        sync();
        return r;
    }
    struct Mask {
        int len;
        Half *mask;
        int *bins;
    };
    Mask window[2];
    // The sliding cache is 1024 entries plus the prefill block padded
    // to the next multiple of 256. Maintain its physical traversal order
    // when it wraps, including a speculative block crossing the boundary.
    static constexpr int Ring = 1280;
    void masks(int end, bool bins) {
        int len = (end + 255) & ~255, shortLen = std::min(len, Ring);
        Half *base = alloc<Half>(len * n), *local = end > 1024 ? alloc<Half>(shortLen * n) : base;
        int *dist = bins ? alloc<int>(len * n) : nullptr;
        int *shortDist = bins && len > Ring ? alloc<int>(shortLen * n) : dist;
        int sentinel = std::min(1024, (end + 15) & ~15);
        for (int t = id; t < n; t += nth) {
            for (int j = 0; j < len; j++) {
                int gap = pos + t - j;
                if (bins)
                    dist[t * len + j] = unsigned(gap) < 1024 ? gap : sentinel;
                base[t * len + j] = gap < 0 ? 0xfc00 : 0;
            }
            if (base != local)
                for (int j = 0; j < shortLen; j++) {
                    int gap = (pos + t - j) % Ring;
                    local[t * shortLen + j] = unsigned(gap) >= 1024 ? 0xfc00 : 0;
                    if (shortDist != dist)
                        shortDist[t * shortLen + j] = unsigned(gap) < 1024 ? gap : sentinel;
                }
        }
        window[0] = {len, base, dist};
        window[1] = {shortLen, local, shortDist};
        sync();
    }
    void storeKV(int slot, bool local, float *k, float *v) {
        for (int i = id; i < n; i += nth) {
            int row = local ? (pos + i) % Ring : pos + i;
            ggml_fp32_to_fp16_row(k + i * K, e.mem.keys(slot) + row * K, K);
            ggml_fp32_to_fp16_row(v + i * K, e.mem.values(slot) + row * K, K);
        }
        sync();
    }
    float *attend(int slot, bool local, float *q, float *k, float *v, float *bias = nullptr, int bins = 1025) {
        storeKV(slot, local, k, v);
        auto mask = window[local];
        auto x = view(q, H, n, Heads);
        x.nb[1] = Q * 4;
        x.nb[2] = H * 4;
        auto keys = view(e.mem.keys(slot), H, mask.len, 8, F16);
        keys.nb[1] = K * 2;
        keys.nb[2] = H * 2;
        auto vals = keys;
        vals.data = e.mem.values(slot);
        auto m = view(mask.mask, mask.len, n, 1, F16);
        auto r = rows(Q);
        auto y = view(r, H, Heads, n);
        y.op = GGML_OP_FLASH_ATTN_EXT;
        const float scale = 1.f / sqrtf(128.f);
        memcpy(y.op_params, &scale, 4);
        y.src[0] = &x;
        y.src[1] = &keys;
        y.src[2] = &vals;
        y.src[3] = &m;
        static float zero[Heads] = {};
        auto sk = view(zero, Heads), b = view(bias, bins, Heads, n), idx = view(mask.bins, mask.len, n, 1, I32);
        if (bias) {
            y.src[4] = &sk;
            y.src[6] = &b;
            y.src[7] = &idx;
        }
        ggml_compute_forward_flash_attn_ext(&p, &y);
        sync();
        return r;
    }
    void layer(int physical, float *input, float *output, Stack &blocks, const Stack *bank, float *last);
    void forward(const int32_t *ids, bool all);
    void inject();
    int propose(int anchor, int limit, int *guesses);
};
} // namespace n2cpu
