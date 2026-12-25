// Exercise the helper handoff without a model, architecture-specific
// intrinsics or any threads from ggml. Compile with C++17 and -pthread.
#include "../looped_moe_cpu/native/expert_team.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>

static void check(bool ok) {
    if (!ok)
        std::abort();
}

struct Work {
    std::atomic<int> &ticket;
    std::atomic<int> *seen;
    int limit;
    void drain() const {
        for (;;) {
            int j = ticket.fetch_add(1, std::memory_order_relaxed);
            if (j >= limit)
                return;
            ++seen[j];
        }
    }
};

int main() {
    fast::ExpertTeam team;
    for (int extra : {0, 1, 6, 2, 0}) {
        team.reset(extra);
        check(team.enabled() == (extra != 0));
        if (!extra)
            continue;
        for (int step = 0; step < 1000; ++step) {
            std::atomic<int> ticket{0}, seen[129];
            for (auto &n : seen)
                n.store(0);
            int limit = (37 * step) % 129;
            const Work job{ticket, seen, limit};
            team.publish(job);
            if (step % 4 == 0)
                std::this_thread::yield();
            job.drain();
            team.finish();
            for (int j = 0; j < 129; ++j)
                check(seen[j] == (j < limit));
        }
        float output = 0;
        auto wrong = [&](bool share) { output = share ? -2.f : 2.f; };
        team.calibrate(1, 0, &output, sizeof output, wrong, [] {}, [] {});
        check(output == 2.f && team.mode[1] == fast::ExpertTeam::Primary);
    }
    std::puts("PASS: 3000 expert handoffs, restart, shutdown and mismatch fallback");
}
