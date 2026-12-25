#include "target.hpp"
#include "draft.hpp"
using namespace n2cpu;
namespace {
std::unique_ptr<Engine> engine;
#ifdef NATIVE_VERIFY
std::vector<float> history;
#endif
int choose(int index) {
    const float *x = engine->logits + V * index;
#ifdef NATIVE_VERIFY
    history.insert(history.end(), x, x + V);
#endif
    auto best = std::max_element(x, x + V);
    return std::isfinite(*best) ? int(best - x) : -1;
}
// Only the last three convolution inputs are needed by the next forward pass.
size_t snapshot(Engine &e, int len, bool save) {
    const int layers = e.ahead ? Visits + 3 : Visits;
    const size_t rows = size_t(len) * K;
    const int past = std::min(3, len);
    if (save) {
        e.savedKV.resize(layers * 2 * rows);
        e.savedHistory.resize(Visits * past * (2 * K + 2 * D));
    }
    auto transfer = [&](void *live, void *copy, size_t bytes) {
        if (save)
            memcpy(copy, live, bytes);
        else
            memcpy(live, copy, bytes);
    };
    for (int i = 0; i < layers; i++) {
        transfer(e.mem.keys(i), e.savedKV.data() + 2 * i * rows, rows * 2);
        transfer(e.mem.values(i), e.savedKV.data() + (2 * i + 1) * rows, rows * 2);
    }
    float *cursor = e.savedHistory.data();
    for (int i = 0; i < Visits; i++) {
        float *base = e.mem.state(i);
        for (int width : {K, K, D, D}) {
            for (int t = len - past; t < len; t++) {
                transfer(base + t % History * width, cursor, width * 4);
                cursor += width;
            }
            base += width * History;
        }
    }
    if (e.ahead)
        transfer(e.markov, e.savedMarkov, D * 4);
    return e.savedKV.size() * 2 + e.savedHistory.size() * 4 + (e.ahead ? D * 4 : 0);
}
} // namespace
#ifdef NATIVE_VERIFY
extern "C" void trace_clear() {
    history.clear();
}
extern "C" size_t trace_count() {
    return history.size() / V;
}
extern "C" const float *trace_data() {
    return history.data();
}
#endif
// Single serialized session. This interface also works with the original CLI.
extern "C" int load_model(const char *path, const char *aux, int threads, int limit, int slots, int k) {
    if (engine || threads < 1 || threads > 16 || k < 0 || k > 7 || limit != Ctx || !path || slots < 0 ||
        slots > 128)
        return -1;
    try {
        ggml_log_set(
            [](ggml_log_level level, const char *msg, void *) {
                if (level >= GGML_LOG_LEVEL_ERROR)
                    fputs(msg, stderr);
            },
            nullptr);
#ifdef _OPENMP
        omp_set_dynamic(0);
#endif
        auto e = std::make_unique<Engine>();
        e->init(path, aux, threads, slots, k);
        engine = std::move(e);
        return 0;
    } catch (const std::exception &err) {
        fprintf(stderr, "Neutrino-2: %s\n", err.what());
        return k ? -5 : -2;
    }
}
extern "C" int advance(const int *ids, int count, int pos) {
    if (!engine || !ids || count < 1 || count > Batch || pos < 0 || pos > Ctx - count)
        return -1;
    auto &e = *engine;
    if (pos != 0 && pos != e.position)
        return -2;
    for (int i = 0; i < count; i++)
        if (unsigned(ids[i]) >= V)
            return -3;
    e.parallel([&](int id, int nth) {
        Worker(e, count, pos, id, nth).forward(ids, false);
        if (e.ahead)
            Worker(e, count, pos, id, nth).inject();
    });
    e.position = pos + count;
    return choose(0);
}
extern "C" int next_block(int anchor, int pos, int k, int *out) {
    if (!engine || !out || pos <= 0 || pos != engine->position || k < 0 || k > engine->ahead ||
        pos + k >= Ctx || unsigned(anchor) >= V)
        return -1;
    auto &e = *engine;
    int ids[8] = {anchor}, keep = 0;
    e.parallel([&](int id, int nth) {
        int steps = k ? Worker(e, 1, pos, id, nth).propose(anchor, k, ids + 1) : 0;
        ggml_barrier(e.team);
        Worker(e, steps + 1, pos, id, nth).forward(ids, true);
        if (!id) {
            out[8] = steps;
            for (int i = 0; i <= steps; i++) {
                int token = choose(i);
                if (token < 0) {
                    keep = -3;
                    break;
                }
                out[keep++] = token;
                if (i == steps || ids[i + 1] != token)
                    break;
            }
        }
        ggml_barrier(e.team);
        if (e.ahead && keep > 0)
            Worker(e, keep, pos, id, nth).inject();
    });
    if (keep > 0)
        e.position += keep;
    return keep;
}
extern "C" int remember_prefix() {
    if (!engine || !engine->position || engine->position > Batch)
        return 0;
    auto &e = *engine;
    e.prefix = 0;
    try {
        int bytes = snapshot(e, e.position, true);
        e.prefix = e.position;
        return bytes;
    } catch (const std::exception &) {
        return 0;
    }
}
extern "C" int restore_prefix() {
    if (!engine || !engine->prefix)
        return 0;
    auto &e = *engine;
    snapshot(e, e.prefix, false);
    return e.position = e.prefix;
}
extern "C" void close_model() {
    engine.reset();
}
