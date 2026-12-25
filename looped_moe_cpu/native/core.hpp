#pragma once
// Single-request, fixed-shape runtime for the local Neutrino-2 checkpoints.
// ggml supplies the GGUF reader, leaf CPU functions and worker pool.
// No llama context or per-layer graph construction is needed.
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ops.h"
#include "ggml-backend.h"
#include "traits.h"
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "vectors.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" void n2_setup(int);
extern "C" bool n2_gemm(const ggml_compute_params *, ggml_tensor *);
extern "C" void n2_gemm_config(int);
bool n2_experts(const ggml_compute_params *, ggml_tensor *);
extern "C" void ggml_vec_dot_f32(int, float *, size_t, const float *, size_t, const float *, size_t, int);
extern "C" double ggml_vec_soft_max_f32(int, float *, const float *, float);

namespace n2cpu {
using T = ggml_tensor;
using P = ggml_compute_params;
using Half = ggml_fp16_t;
using std::string;
constexpr int D = 2304, Q = 3072, K = 1024, H = 128, Heads = 24, R = 16, F = 1152;
constexpr int V = 200058, DraftV = 32826, Ctx = 4096, Batch = 128, End = 199998;
constexpr int LoopBegin = 6, LoopEnd = 18, Visits = 48, History = 16;
constexpr size_t MiB = 1 << 20;
constexpr auto F32 = GGML_TYPE_F32;
constexpr auto I32 = GGML_TYPE_I32;
constexpr auto F16 = GGML_TYPE_F16;
float *fp(T *t) {
    return static_cast<float *>(t->data);
}
struct Mapping {
    void *data = nullptr;
    size_t size = 0;
    Mapping() = default;
    Mapping(const Mapping &) = delete;
    ~Mapping() {
        if (data)
            munmap(data, size);
    }
    void allocate(size_t n, int fd = -1) {
        size = n;
        const bool file = fd >= 0;
        auto p = mmap(nullptr, size, PROT_READ | (file ? 0 : PROT_WRITE),
                      MAP_PRIVATE | (file ? 0 : MAP_ANONYMOUS), fd, 0);
        if (p == MAP_FAILED)
            throw std::bad_alloc();
        data = p;
        lanes::hint(data,size);
    }
};
struct Weights {
    Mapping bytes;
    ggml_context *meta = nullptr;
    gguf_context *file = nullptr;
    ~Weights() {
        if (file)
            gguf_free(file);
        if (meta)
            ggml_free(meta);
    }
    void load(const char *path, const char *arch, size_t expected) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error("Cannot open GGUF");
        struct stat st{};
        if (fstat(fd, &st) || size_t(st.st_size) != expected) {
            close(fd);
            throw std::runtime_error("Unexpected checkpoint size");
        }
        try {
            bytes.allocate(expected, fd);
        } catch (...) {
            close(fd);
            throw;
        }
        close(fd);
        file = gguf_init_from_file(path, {true, &meta});
        if (!file || !meta)
            throw std::runtime_error("GGUF metadata error");
        auto k = gguf_find_key(file, "general.architecture");
        if (k < 0 || strcmp(gguf_get_val_str(file, k), arch))
            throw std::runtime_error("Unexpected architecture");
        for (int i = 0; i < gguf_get_n_tensors(file); i++) {
            auto t = get(gguf_get_tensor_name(file, i));
            auto off = gguf_get_data_offset(file) + gguf_get_tensor_offset(file, i);
            if (off > expected || ggml_nbytes(t) > expected - off)
                throw std::runtime_error("Tensor outside GGUF");
            t->data = static_cast<char *>(bytes.data) + off;
        }
    }
    float scalar(const char *key) {
        auto k = gguf_find_key(file, key);
        if (k < 0)
            throw std::runtime_error(key);
        return gguf_get_val_f32(file, k);
    }
    T *get(const string &name) {
        auto t = ggml_get_tensor(meta, name.c_str());
        if (!t)
            throw std::runtime_error("Missing " + name);
        return t;
    }
};
struct BankPair {
    T *data, *index, *scale, *sign, *rot, *book;
    void bind(Weights &m, const string &stem, int width) {
        data = m.get(stem + "tb_data");
        index = m.get(stem + "tb_index");
        scale = m.get(stem + "tb_scale");
        sign = m.get(stem + "tb_rot_sign");
        rot = m.get(stem + "tb_rot_q");
        book = m.get("trellis_codebook");
        const int *v = static_cast<int *>(index->data);
        if (index->ne[1] != 128 || data->type != I32 || index->type != I32)
            throw std::runtime_error(stem);
        for (int e = 0; e < 128; e++) {
            int off = v[e * 2], rate = v[e * 2 + 1];
            if (off < 0 || rate < 4 || rate > 8 ||
                int64_t(off) + D * (width / 576) * ((144 * rate + 31) / 32) > data->ne[0])
                throw std::runtime_error("Expert span error");
        }
    }
};
struct Control {
    T *down, *gain, *forget;
};
struct Layer {
    bool window;
    T *q, *k, *v, *o, *gate, *relative, *qClip, *rClip, *sink, *aq, *fq, *fn, *router, *bias;
    T *an[3], *conv[4], *dynamic[2] = {}, *message = nullptr;
    Control ctl[4];
    BankPair gu, dn;
    std::vector<float> relWeights;
    void bind(Weights &m, int i) {
        window = (i % 6) != 5;
        const string b = "blk." + std::to_string(i) + ".";
        auto w = [&](string a) { return m.get(b + a + ".weight"); };
        q = w("attn_q");
        k = w("attn_k");
        v = w("attn_v");
        o = w("attn_output");
        gate = w("attn_gate");
        relative = w("attn_rel");
        sink = w("attn_sink_proj");
        qClip = w("attn_q_clip");
        rClip = w("attn_rel_clip");
        auto raw = fp(w("attn_rel_bias"));
        relWeights.resize(1025 * R);
        // Consecutive lanes are consecutive distances at a fixed dimension.
        for (int j = 0; j < R; j++)
            for (int d = 0; d < 1024; d++)
                relWeights[1024 * j + d] = raw[d * R + j];
        aq = i ? w("attn_res_query") : nullptr;
        fq = w("ffn_res_query");
        fn = w("ffn_norm");
        router = w("ffn_gate_inp");
        bias = m.get(b + "exp_probs_b.bias");
        conv[0] = w("attn_k_conv");
        conv[1] = w("attn_v_conv");
        conv[2] = w("attn_post_conv");
        conv[3] = w("ffn_post_conv");
        if (window)
            an[0] = an[1] = an[2] = w("attn_norm");
        else {
            an[0] = w("attn_q_inp_norm");
            an[1] = w("attn_k_inp_norm");
            an[2] = w("attn_v_inp_norm");
            dynamic[0] = w("attn_k_conv_proj");
            dynamic[1] = w("attn_v_conv_proj");
        }
        if (i >= LoopBegin && i < LoopEnd) {
            message = w("loop_msg_query");
            int j = 0;
            for (string name : {"q", "k", "v", "ffn"}) {
                auto c = "loop_" + name + "_ctrl_";
                ctl[j++] = {w(c + "down"), w(c + "gain"), w(c + "forget")};
            }
        }
        gu.bind(m, b + "ffn_gate_up_exps.", D);
        dn.bind(m, b + "ffn_down_exps.", F);
    }
};
struct DraftLayer {
    T *q, *k, *v, *o, *qn, *kn, *norm, *fn, *gate, *up, *down, *mix, *cn, *ck, *cv, *ckn;
    void bind(Weights &m, int i) {
        string b = "blk." + std::to_string(i) + ".";
        auto w = [&](string key) { return m.get(b + key + ".weight"); };
        q = w("attn_q");
        k = w("attn_k");
        v = w("attn_v");
        o = w("attn_output");
        qn = w("attn_q_norm");
        kn = w("attn_k_norm");
        norm = w("attn_norm");
        fn = w("ffn_norm");
        gate = w("ffn_gate");
        up = w("ffn_up");
        down = w("ffn_down");
        mix = w("ctx_mix");
        cn = w("ctx_norm");
        ck = w("attn_k_ctx");
        cv = w("attn_v_ctx");
        ckn = w("attn_k_ctx_norm");
    }
};
inline T view(void *data, int a, int b = 1, int c = 1, ggml_type type = F32) {
    T t{};
    t.data = data;
    t.type = type;
    t.ne[0] = a;
    t.ne[1] = b;
    t.ne[2] = c;
    t.ne[3] = 1;
    t.nb[0] = type == F16 ? 2 : 4;
    t.nb[1] = a * t.nb[0];
    t.nb[2] = b * t.nb[1];
    t.nb[3] = c * t.nb[2];
    return t;
}
inline lanes::F sigmoid(lanes::F x) {
    const auto one = lanes::splat(1);
    return lanes::div(one, lanes::add(one, lanes::exp(lanes::sub(lanes::zero(), x))));
}
inline lanes::F capvec(lanes::F x, float c) {
    return lanes::mul(lanes::tanh(lanes::mul(x, lanes::splat(1.f / c))), lanes::splat(c));
}
inline void normrow(float *y, const float *x, int dim, const float *w = nullptr, float eps = 1e-6f) {
    double sum = 0;
    for (int i = 0; i < dim; i++)
        sum += double(x[i] * x[i]);
    float mean = float(sum / dim), s = 1.f / sqrtf(mean + eps);
    if (w) {
        for (int i = 0; i < dim; i++)
            y[i] = x[i] * s * w[i];
    } else {
        for (int i = 0; i < dim; i++)
            y[i] = x[i] * s;
    }
}
inline void cliprow(float *x, const float *w, int dim, float lim) {
    if (w)
        for (int i = 0; i < dim; i++)
            x[i] *= w[i];
    double sum = 0;
    for (int i = 0; i < dim; i++)
        sum += double(x[i] * x[i]);
    float s = 1.f / std::max(sqrtf(float(sum)), lim);
    for (int i = 0; i < dim; i++)
        x[i] = (x[i] * s) * lim;
}
struct Memory {
    static constexpr size_t stateSize = History * (2 * K + 2 * D);
    Mapping kv, conv;
    void init() {
        kv.allocate(size_t(Visits + 3) * 2 * Ctx * K * 2);
        conv.allocate(Visits * stateSize * 4);
    }
    Half *keys(int i) { return (Half *)kv.data + size_t(i) * 2 * Ctx * K; }
    Half *values(int i) { return keys(i) + Ctx * K; }
    float *state(int i) { return (float *)conv.data + i * stateSize; }
};
struct Engine {
    Weights main, mini;
    std::vector<ggml_backend_buffer_t> q4;
    // The draft's Q4_0 inner projections use the same interleaved CPU
    // layout as the reference. Reordering these blocks is lossless.
    void pack(T *w) {
        if (w->type != GGML_TYPE_Q4_0 || w->ne[1] % 8)
            throw std::runtime_error("Draft shape");
        size_t bytes = ggml_nbytes(w);
        auto raw = w->data;
        auto b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_repack_buffer_type(), bytes);
        if (!b)
            throw std::bad_alloc();
        q4.push_back(b);
        w->data = nullptr;
        if (ggml_backend_tensor_alloc(b, w, ggml_backend_buffer_get_base(b)) != GGML_STATUS_SUCCESS ||
            !w->extra)
            throw std::runtime_error("Draft repack");
        ggml_backend_tensor_set(w, raw, 0, bytes);
    }
    Layer layer[24];
    DraftLayer draft[3];
    T *emb, *embNorm, *readout, *outNorm, *head;
    T *draftEmb, *draftNorm, *draftBias, *mix, *mixNorm, *rec, *dhead, *dnorm;
    int *map;
    float depsilon, dcap;
    Memory mem;
    int threads = 4, position = 0, ahead = 0, prefix = 0;
    ggml_threadpool *team = nullptr;
#ifndef _OPENMP
    // A single persistent custom operation enlists the native ggml pool.
    // Its barrier must have the same participant count as the leaf kernels.
    ggml_context *dispatch_ctx = nullptr;
    ggml_cgraph *dispatch_graph = nullptr;
    ggml_cplan plan{};
    void (*run)(void *, int, int) = nullptr;
    void *job = nullptr;
    static void dispatch(T *, const T *, int id, int count, void *arg) {
        auto &e = *static_cast<Engine *>(arg);
        e.run(e.job, id, count);
    }
#endif
    template<class Fn> void parallel(Fn fn) {
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
        { fn(omp_get_thread_num(), omp_get_num_threads()); }
#else
        run = [](void *data, int id, int count) { (*static_cast<Fn *>(data))(id, count); };
        job = &fn;
        if (ggml_graph_compute(dispatch_graph, &plan) != GGML_STATUS_SUCCESS)
            std::abort();
        job = nullptr;
#endif
    }
    static constexpr size_t ArenaBytes = 168 * MiB;
    Mapping scratch, workspace;
    alignas(64) float taps[4][Batch * D], markov[D], savedMarkov[D], logits[8 * V];
    std::vector<Half> savedKV;
    std::vector<float> savedHistory;
#ifdef NATIVE_HOOKS
    bool test = false;
#else
    static constexpr bool test = false;
#endif
    ~Engine() {
        for (auto b : q4)
            ggml_backend_buffer_free(b);
        if (team)
            ggml_threadpool_free(team);
#ifndef _OPENMP
        if (dispatch_ctx) ggml_free(dispatch_ctx);
#endif
        n2_setup(-1);
        n2_gemm_config(0);
    }
    void init(const char *path, const char *aux, int nthreads, int slots, int k) {
        threads = nthreads;
        ahead = k;
#ifdef NATIVE_HOOKS
        test = getenv("NATIVE_TEST") != nullptr;
#endif
        ggml_cpu_init();
        main.load(path, "inkling2_loop", 5897641408ULL);
        for (int i = 0; i < 24; i++)
            layer[i].bind(main, i);
        emb = main.get("token_embd.weight");
        embNorm = main.get("token_embd_norm.weight");
        readout = main.get("output_res_query.weight");
        outNorm = main.get("output_norm.weight");
        head = main.get("output.weight");
        if (k) {
            mini.load(aux, "dflash", 244742592ULL);
            for (int i = 0; i < 3; i++)
                draft[i].bind(mini, i);
            for (auto &d : draft)
                for (T *w : {d.q, d.k, d.v, d.o, d.up, d.gate, d.down, d.ck, d.cv})
                    pack(w);
            draftEmb = mini.get("draft_embd.weight");
            draftNorm = mini.get("token_embd_norm.weight");
            draftBias = mini.get("token_embd_norm.bias");
            mix = mini.get("markov_ctx_mix.weight");
            mixNorm = mini.get("markov_ctx_norm.weight");
            rec = mini.get("rec_norm.weight");
            dhead = mini.get("output.weight");
            dnorm = mini.get("output_norm.weight");
            map = (int *)mini.get("d2t")->data;
            depsilon = mini.scalar("dflash.attention.layer_norm_rms_epsilon");
            dcap = mini.scalar("dflash.final_logit_softcapping");
        }
        mem.init();
        scratch.allocate(ArenaBytes);
        workspace.allocate(12 * MiB);
        auto opts = ggml_threadpool_params_default(threads);
        team = ggml_threadpool_new(&opts);
        if (!team)
            throw std::bad_alloc();
#ifndef _OPENMP
        dispatch_ctx = ggml_init({MiB, nullptr, false});
        if (!dispatch_ctx) throw std::bad_alloc();
        dispatch_graph = ggml_new_graph_custom(dispatch_ctx, 8, false);
        auto dummy = ggml_new_tensor_1d(dispatch_ctx, GGML_TYPE_F32, 1);
        auto op = ggml_map_custom1_inplace(dispatch_ctx, dummy, dispatch, GGML_N_TASKS_MAX, this);
        ggml_build_forward_expand(dispatch_graph, op);
        plan = ggml_graph_plan(dispatch_graph, threads, team);
        if (plan.work_size > workspace.size || plan.n_threads != threads)
            throw std::runtime_error("Invalid CPU worker plan");
        plan.work_data = static_cast<uint8_t *>(workspace.data);
#endif
        n2_setup(slots);
#ifdef LOOPED_NEON
        n2_gemm_config(slots == 0 ? 2 : 1);
#else
        n2_gemm_config(1);
#endif
    }
};
} // namespace n2cpu
