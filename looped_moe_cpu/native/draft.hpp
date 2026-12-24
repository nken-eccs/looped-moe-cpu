#pragma once
#include "worker.hpp"
extern "C" void ggml_vec_swiglu_f32(int, float *, const float *, const float *);
namespace n2cpu {
// The three-layer Neutrino draft uses NeoX RoPE. The target itself uses
// learned relative logits and does not use this rotary transform.
inline void rotate(Worker &w, float *x, int heads, T *norm) {
    for (int i = w.id; i < w.n * heads; i += w.nth)
        normrow(x + i * H, x + i * H, H, fp(norm), w.e.depsilon);
    w.sync();
    int positions[Batch];
    std::iota(positions, positions + w.n, w.pos);
    auto src = view(x, H, heads, w.n), dst = src, idx = view(positions, w.n, 1, 1, I32);
    dst.src[0] = &src;
    dst.src[1] = &idx;
    dst.op = GGML_OP_ROPE;
    dst.op_params[1] = H;
    dst.op_params[2] = GGML_ROPE_TYPE_NEOX;
    dst.op_params[4] = 131072;
    const float params[] = {1e6f, 1.f, 0.f, 1.f, 32.f, 1.f};
    memcpy(dst.op_params + 5, params, sizeof params);
    ggml_compute_forward_rope(&w.p, &dst);
    w.sync();
}
void Worker::inject() {
    // Only confirmed target features are injected. Rejected suffixes are
    // unreachable as all future reads are bounded by the committed position.
    for (int i = id; i < 4 * n; i += nth) {
        auto a = e.taps[i / n] + D * (i % n);
        normrow(a, a, D, nullptr, e.depsilon);
    }
    sync();
    auto mixrow = [&](float *dst, T *mix, T *weight, int t) {
        auto m = fp(mix);
        for (int j = 0; j < D; j++) {
            float z = e.taps[0][D * t + j] * m[j];
            for (int a = 1; a < 4; a++)
                z += e.taps[a][D * t + j] * m[D * a + j];
            dst[j] = z;
        }
        normrow(dst, dst, D, fp(weight), e.depsilon);
    };
    if (!id)
        mixrow(e.markov, e.mix, e.mixNorm, n - 1);
    const size_t mark = offset;
    for (int i = 0; i < 3; i++) {
        DraftLayer &d = e.draft[i];
        float *x = rows(D);
        for (int t = id; t < n; t += nth)
            mixrow(x + t * D, d.mix, d.cn, t);
        sync();
        auto k = mm(d.ck, x), v = mm(d.cv, x);
        rotate(*this, k, 8, d.ckn);
        probe("injected_K", k, K * n);
        probe("injected_V", v, K * n);
        storeKV(Visits + i, i != 1, k, v);
        offset = mark;
    }
}
// A confidence failure ends speculation before running the remaining steps.
// Only the top two reduced-vocabulary scores are needed for greedy decoding.
int Worker::propose(int anchor, int limit, int *guesses) {
    float *emb = rows(D), *rec = rows(D);
    if (!id) {
        embedding(e.emb, anchor, emb);
        memcpy(rec, e.markov, 4 * D);
    }
    sync();
    auto base = offset;
    for (int step = 0; step < limit; step++, pos++) {
        offset = base;
        masks(e.position + limit + 1, false);
        auto inp = norm(emb, e.draftNorm, e.depsilon);
        for (int j = D * id / nth; j < D * (id + 1) / nth; j++)
            inp[j] = (inp[j] + fp(e.draftBias)[j]) + rec[j];
        sync();
        probe("draft_in", inp, D);
        for (int layer = 0; layer < 3; layer++) {
            auto &d = e.draft[layer];
            auto x = norm(inp, d.norm, e.depsilon);
            float *q = mm(d.q, x), *k = mm(d.k, x), *v = mm(d.v, x);
            rotate(*this, q, Heads, d.qn);
            rotate(*this, k, 8, d.kn);
            auto att = attend(Visits + layer, layer != 1, q, k, v);
            auto ff = mm(d.o, att);
            sum(ff, ff, inp, D);
            x = norm(ff, d.fn, e.depsilon);
            auto u = mm(d.up, x), g = mm(d.gate, x);
            const int begin = (9216 / 16) * id / nth * 16, end = (9216 / 16) * (id + 1) / nth * 16;
            ggml_vec_swiglu_f32(end - begin, g + begin, g + begin, u + begin);
            sync();
            inp = mm(d.down, g);
            sum(inp, inp, ff, D);
            probe("draft_layer", inp, D);
        }
        float *y = norm(inp, e.dnorm, e.depsilon), *scores = rows(DraftV);
        project(y, e.dhead, scores, 1, e.dcap);
        int *best = alloc<int>(1);
        if (!id) {
            int hi = 0, lo = 1;
            if (scores[hi] < scores[lo])
                std::swap(hi, lo);
            for (int i = 2; i < DraftV; i++) {
                if (scores[i] > scores[hi]) {
                    lo = hi;
                    hi = i;
                } else if (scores[i] > scores[lo])
                    lo = i;
            }
            const float minGap = step < 2 ? 1.4f : 2.f;
            *best = -1;
            if (unsigned(e.map[hi]) < End && scores[hi] - scores[lo] >= minGap) {
                *best = hi;
                guesses[step] = e.map[hi];
                if (step + 1 < limit) {
                    embedding(e.draftEmb, hi, emb);
                    normrow(rec, inp, D, fp(e.rec), e.depsilon);
                }
            }
        }
        sync();
        if (*best < 0)
            return step;
    }
    return limit;
}
} // namespace n2cpu
