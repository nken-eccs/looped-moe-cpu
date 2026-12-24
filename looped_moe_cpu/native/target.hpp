#pragma once
#include "worker.hpp"
namespace n2cpu {
void Worker::layer(int physical, float *input, float *output, Stack &blocks, const Stack *bank, float *last) {
    Layer &w = e.layer[physical];
    const size_t base = offset;
    const int count = n * D;
    float *message[4] = {};
    if (bank) {
        for (auto &a : message)
            a = rows(D);
        mix(*bank, last, w.message, message);
    }
    float *res = rows(D);
    size_t reuse = offset;
    float *in[3] = {rows(D), rows(D), rows(D)};
    if (w.aq)
        mix(blocks, input, w.aq, in);
    else {
        for (int t = id; t < n; t += nth)
            memcpy(in[0] + D * t, input + D * t, D * 4);
        sync();
    }
    if (w.window && bank) {
        for (int t = id; t < n; t += nth)
            for (int j = 1; j < 3; j++)
                memcpy(in[j] + D * t, in[0] + D * t, D * 4);
        sync();
    }
    const int independent = w.window && !bank ? 1 : 3;
    for (int j = 0; j < independent; j++)
        if (bank)
            control(w.ctl[j], in[j], message[j]);
    for (int a = id; a < n * independent; a += nth) {
        int j = a % independent, t = a / independent;
        auto v = in[j] + D * t;
        normrow(v, v, D, fp(w.an[j]));
    }
    sync();
    if (independent == 1)
        in[1] = in[2] = in[0];
    probe("attn_input", in[0], count);
    float *q = mm(w.q, in[0]), *k0 = mm(w.k, in[1]), *v0 = mm(w.v, in[2]), *r = mm(w.relative, in[0]);
    probe("key0", k0, K * n);
    probe("query0", q, Q * n);
    float *k = convolve(k0, w.conv[0], 0, w.window ? nullptr : mm(w.dynamic[0], in[1]));
    float *v = convolve(v0, w.conv[1], K, w.window ? nullptr : mm(w.dynamic[1], in[2]));
    probe("keyconv", k, n * K);
    // At position < 8192 the log-based Q and R scale is exactly 1.
    for (int j = id; j < n * Heads; j += nth) {
        cliprow(q + j * H, fp(w.qClip) + (j % Heads) * H, H, 22.627416997969522f);
        cliprow(r + j * R, fp(w.rClip) + (j % Heads) * R, R, 8.f);
    }
    for (int j = id; j < n * 8; j += nth) {
        cliprow(k + j * H, nullptr, H, 22.627416997969522f);
        normrow(v + j * H, v + j * H, H);
    }
    sync();
    probe("Qcur", q, n * Q);
    probe("Kcur", k, n * K);
    probe("Vcur", v, n * K);
    probe("Rcur", r, n * R * Heads);
    auto sink = mm(w.sink, in[0]);
    // Project only reachable distances. Accumulate each column in the
    // original 16-term order, with separate product and add rounding.
    const int extent = std::min(1024, (pos + n + 15) & ~15);
    const int bins = extent + 1;
    float *bias = rows(Heads * bins);
    for (int j = n * Heads * id / nth; j < n * Heads * (id + 1) / nth; j++) {
        auto y = bias + j * bins;
        for (int d = 0; d < extent; d += 16) {
            __m512 sum = _mm512_setzero_ps();
            for (int a = 0; a < R; a++) {
                auto v = _mm512_loadu_ps(w.relWeights.data() + a * 1024 + d);
                sum = _mm512_add_ps(sum, _mm512_mul_ps(v, _mm512_set1_ps(r[j * R + a])));
            }
            _mm512_storeu_ps(y + d, _mm512_sub_ps(sum, _mm512_set1_ps(sink[j])));
        }
        y[extent] = 0.f - sink[j];
    }
    sync();
    auto att = attend(visit, w.window, q, k, v, bias, bins);
    probe("attn", att, n * Q);
    auto gate = mm(w.gate, in[0]);
    for (int j = id * 16; j < n * Q; j += 16 * nth) {
        auto z = _mm512_mul_ps(_mm512_loadu_ps(att + j), sigmoid(_mm512_loadu_ps(gate + j)));
        _mm512_storeu_ps(att + j, z);
    }
    sync();
    float *a = convolve(mm(w.o, att), w.conv[2], 2 * K);
    for (int t = id; t < n; t += nth) {
        if (physical % 6 == 0) {
            normrow(blocks.s[blocks.count] + t * D, input + t * D, D);
            memcpy(res + t * D, a + t * D, D * 4);
        } else
            for (int j = t * D; j < (t + 1) * D; j++)
                res[j] = input[j] + a[j];
    }
    if (physical % 6 == 0)
        blocks.count++;
    sync();
    offset = reuse;
    probe("ffn_inp", res, count);
    // Keep the individual experts in router order to preserve the rounding
    // of the 8-way sum. Only independent rows are scheduled dynamically.
    auto mixed = rows(D);
    mix(blocks, res, w.fq, &mixed);
    probe("ffn_mix", mixed, count);
    if (bank)
        control(w.ctl[3], mixed, message[3]);
    float *x = norm(mixed, w.fn);
    auto scores = mm(w.router, x);
    probe("ffn_norm", x, count);
    probe("router", scores, n * 128);
    int *ids = alloc<int>(n * 8);
    float *weight = rows(8);
    for (int t = id; t < n; t += nth) {
        alignas(64) float probs[128], rank[128];
        int order[128];
        for (int i = 0; i < 128; i += 16) {
            const auto v = sigmoid(_mm512_loadu_ps(scores + t * 128 + i));
            _mm512_store_ps(probs + i, v);
            _mm512_store_ps(rank + i, _mm512_add_ps(v, _mm512_loadu_ps(fp(w.bias) + i)));
        }
        std::iota(order, order + 128, 0);
        std::sort(order, order + 128, [&](int a, int b) { return rank[a] > rank[b]; });
        double total = 0;
        for (int i = 0; i < 8; i++) {
            ids[t * 8 + i] = order[i];
            total += probs[order[i]];
        }
        float divisor = float(total) + 1e-20f;
        for (int i = 0; i < 8; i++)
            weight[t * 8 + i] = (probs[order[i]] / divisor) * 8.f;
    }
    sync();
    probe("weights", weight, n * 8);
    auto experts = [&](BankPair &pair, float *inp, int cols, int channels) {
        auto out = rows(8 * D);
        auto a = view(inp, cols, channels, n), idv = view(ids, 8, n, 1, I32), b = view(out, D, 8, n);
        b.src[0] = pair.data;
        b.src[1] = &a;
        b.src[2] = &idv;
        b.src[3] = pair.index;
        b.src[4] = pair.scale;
        b.src[5] = pair.book;
        b.src[6] = pair.sign;
        b.src[7] = pair.rot;
        if (!n2_experts(&p, &b))
            std::abort();
        sync();
        return out;
    };
    auto gu = experts(w.gu, x, D, 1);
    probe("up", gu, count * 8);
    auto act = rows(8 * F);
    for (int j = id; j < n * 8; j += nth) {
        for (int i = 0; i < F; i += 16) {
            auto u = _mm512_loadu_ps(gu + D * j + i), v = _mm512_loadu_ps(gu + D * j + F + i);
            auto g = _mm512_mul_ps(capvec(u, 4.f), sigmoid(u));
            _mm512_storeu_ps(act + j * F + i, _mm512_mul_ps(g, capvec(v, 25.f)));
        }
    }
    sync();
    probe("situ", act, n * 8 * F);
    auto dn = experts(w.dn, act, F, 8);
    probe("down", dn, count * 8);
    for (int t = 0; t < n; t++) {
        auto y = dn + t * 8 * D;
        for (int j = id * 16; j < D; j += 16 * nth) {
            auto z = _mm512_mul_ps(_mm512_loadu_ps(y + j), _mm512_set1_ps(weight[t * 8]));
            for (int f = 1; f < 8; f++) {
                auto term = _mm512_mul_ps(_mm512_loadu_ps(y + j + f * D), _mm512_set1_ps(weight[t * 8 + f]));
                z = _mm512_add_ps(z, term);
            }
            _mm512_storeu_ps(mixed + t * D + j, z);
        }
    }
    sync();
    probe("reduce", mixed, count);
    auto result = convolve(mixed, w.conv[3], 2 * K + D);
    sum(output, res, result, count);
    probe("l_out", output, count);
    offset = base;
}
void Worker::forward(const int32_t *ids, bool all) {
    masks(pos + n, true);
    auto cur = rows(D), next = rows(D), pre = rows(D), bankOut = rows(D);
    for (int t = id; t < n; t += nth) {
        auto x = cur + t * D;
        embedding(e.emb, ids[t], x);
        normrow(x, x, D, fp(e.embNorm));
    }
    sync();
    probe("embedding", cur, n * D);
    Stack stream, prior;
    float *initial = rows(D);
    stream.s[0] = initial;
    float *banks[2][2] = {{rows(D), rows(D)}, {rows(D), rows(D)}};
    auto copy = [&](float *dst, const float *src) {
        for (int t = id; t < n; t += nth)
            memcpy(dst + t * D, src + t * D, 4 * D);
        sync();
    };
    auto step = [&](int i, const Stack *previous) {
        if (e.ahead && (visit == 18 || visit == 30 || visit == 42)) {
            int tap = (visit - 18) / 12;
            copy(e.taps[tap], (previous && i == 6) ? bankOut : cur);
        }
        layer(i, cur, next, stream, previous, bankOut);
        std::swap(cur, next);
        visit++;
    };
    visit = 0;
    for (int i = 0; i < 6; i++)
        step(i, nullptr);
    copy(pre, cur);
    for (int pass = 0; pass < 3; pass++) {
        stream.count = 1;
        stream.s[1] = banks[pass % 2][0];
        stream.s[2] = banks[pass % 2][1];
        if (pass)
            copy(cur, pre);
        for (int i = 6; i < 18; i++)
            step(i, pass ? &prior : nullptr);
        if (pass < 2) {
            prior.count = 1;
            prior.s[0] = stream.s[2];
            copy(bankOut, cur);
        }
    }
    stream.s[3] = rows(D);
    for (int i = 18; i < 24; i++)
        step(i, nullptr);
    mix(stream, cur, e.readout, &next);
    auto final = norm(next, e.outNorm);
    if (e.ahead)
        copy(e.taps[3], final);
    probe("last", final, n * D);
    project(final + (all ? 0 : n - 1) * D, e.head, e.logits, all ? n : 1, 30.f);
    probe("logits", e.logits, (all ? n : 1) * V);
}
} // namespace n2cpu
