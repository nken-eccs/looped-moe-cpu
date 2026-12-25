#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace fast {
// The ggml team runs all layers. Secondary workers can steal whole expert
// row ranges only. They never enter a ggml barrier or touch a subsequent
// layer. Idle workers sleep, including between tokens.
class ExpertTeam {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready, done;
    bool stop = false;
    uint64_t epoch = 0;
    int busy = 0;
    const void *job = nullptr;
    void (*steal)(const void *) = nullptr;

    void worker() {
#if defined(__APPLE__)
        // A scheduling hint. macOS chooses the actual core.
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stop || seen != epoch; });
            if (stop)
                return;
            seen = epoch;
            if (!job)
                continue;
            auto task = job;
            auto execute = steal;
            ++busy;
            lock.unlock();
            execute(task);
            lock.lock();
            if (--busy == 0 && !job)
                done.notify_one();
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto &thread : threads)
            thread.join();
        threads.clear();
    }

  public:
    // Large prompts, miss-heavy generation and cache-heavy generation
    // have different bandwidth requirements. Measure them independently.
    enum Mode { Unknown, Primary, Shared };
    Mode mode[3]{};
    std::vector<float> reference;

    ~ExpertTeam() { shutdown(); }
    void reset(int count) {
        shutdown();
        std::fill_n(mode, 3, Unknown);
        std::vector<float>().swap(reference);
        if (!count)
            return;
        stop = false;
        try {
            reference.resize(32 * 8 * 2304);
            for (int i = 0; i < count; ++i)
                threads.emplace_back(&ExpertTeam::worker, this);
        } catch (const std::exception &) {
            shutdown();
        }
    }
    bool enabled() const { return !threads.empty(); }

    template <class Job> void publish(const Job &task) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++epoch;
            job = &task;
            steal = [](const void *p) { static_cast<const Job *>(p)->drain(); };
        }
        ready.notify_all();
    }
    // Late wakeups are skipped. Wait only for workers that obtained a
    // pointer while this job was open, before its stack frame expires.
    void finish() {
        std::unique_lock<std::mutex> lock(mutex);
        job = nullptr;
        done.wait(lock, [&] { return busy == 0; });
    }

    template <class Run, class Reset, class Sync>
    void calibrate(int bucket, int tid, float *output, size_t bytes, Run run, Reset rewind, Sync sync) {
        using Clock = std::chrono::steady_clock;
        run(false);
        sync();
        if (!tid)
            std::memcpy(reference.data(), output, bytes);
        bool match = true;
        auto timed = [&](bool share) {
            if (!tid)
                rewind();
            sync();
            const auto start = Clock::now();
            run(share);
            sync();
            const double time = (Clock::now() - start).count();
            if (!tid && share && std::memcmp(reference.data(), output, bytes))
                match = false;
            return time;
        };
        double base[3], trial[3];
        for (int i = 0; i < 3; ++i) {
            if (i == 1) {
                base[i] = timed(false);
                trial[i] = timed(true);
            } else {
                trial[i] = timed(true);
                base[i] = timed(false);
            }
        }
        if (!tid) {
            std::sort(base, base + 3);
            std::sort(trial, trial + 3);
            mode[bucket] = match && trial[1] < 0.90 * base[1] ? Shared : Primary;
            if (!match)
                std::memcpy(output, reference.data(), bytes);
            if (std::getenv("N2_PROFILE"))
                std::fprintf(stderr, "Expert class %d: %s (time ratio %.3f, match %d)\n", bucket,
                             mode[bucket] == Shared ? "shared" : "primary", trial[1] / std::max(base[1], 1.),
                             match);
        }
        sync();
    }
};
} // namespace fast
