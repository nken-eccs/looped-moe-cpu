// Included in the private projection namespace. Streaming mode and the ZA
// register file are confined to apple_sme.cpp, including during the probe.
struct ApplePanels {
    struct Choice {
        bool measured = false;
        bool use = false;
    } choices[4];
    bool supported = false;
    std::atomic<bool> mismatch{false};
    N2Panel inputs[8 * 144];
    N2Panel weights[16][144];

    void reset(bool enable) {
        supported = false;
        for (auto &c : choices)
            c = {};
        if (!enable)
            return;
#if defined(__APPLE__)
        int value = 0;
        size_t n = sizeof(value);
        supported = sysctlbyname("hw.optional.arm.FEAT_SME", &value, &n, nullptr, 0) == 0 && value == 1;
#elif defined(__linux__)
        supported = (getauxval(AT_HWCAP2) & HWCAP2_SME) != 0;
#endif
    }

    void pack_inputs(const Input *a, int n, int nb, int tid, int nth) {
        const int work = (n / 16) * nb;
        for (int z = work * tid / nth; z < work * (tid + 1) / nth; ++z) {
            auto &panel = inputs[z];
            const auto src = a + (z / nb) * 16 + (z % nb) * n;
            for (int r = 0; r < 16; ++r) {
                for (int j = 0; j < 8; ++j)
                    std::memcpy(&panel.bytes[j][r * 4], &src[r].v[j], 4);
                panel.scale[r] = src[r].d;
            }
        }
    }

    bool multiply(int tid, const Slab *s, int nb, int n, float *y, int stride) {
        // Convert a single tile from the very same NEON slabs. Reuse that
        // tile for the entire prompt without another copy of the GGUF.
        auto buf = weights[tid];
        for (int k = 0; k < nb; ++k) {
            for (int i = 0; i < 4; ++i) {
                const auto &block = s[i * nb + k];
                for (int j = 0; j < 8; ++j)
                    vst1q_s8(&buf[k].bytes[j][16 * i], block.w[j]);
                vst1q_f32(&buf[k].scale[i * 4], block.d);
            }
        }
        return n2_panel_product(inputs, buf, nb, n / 16, y, stride);
    }

    // Compare both implementations on an actual tile per worker on the
    // first large, previously packed matrix of each prompt size class.
    // Wait for the entire CPU team so contention for matrix units counts.
    void calibrate(Choice &c, const ggml_compute_params *p, const Slab *s, const Input *a, int n, int nb) {
        const int tid = p->ith;
        s += 4 * nb * tid;
        alignas(64) float ref[16 * 128], candidate[16 * 128];
        auto sync = [&] { ggml_barrier(p->threadpool); };
        auto neon = [&] {
            for (int r = 0; r < 4; ++r)
                for (int t = 0; t < n / 16 * 16; t += 8)
                    block<8>(s + r * nb, a + t, n, nb, ref + t * 16 + r * 4, 16, 4);
        };
        auto matrix = [&] {
            if (!multiply(tid, s, nb, n, candidate, 16))
                mismatch.store(true, std::memory_order_relaxed);
        };
        using Clock = std::chrono::steady_clock;
        auto time = [&](auto kernel) {
            sync();
            auto start = Clock::now();
            for (int i = 0; i < 4; ++i) {
                kernel();
                asm volatile("" ::: "memory");
            }
            sync();
            return (Clock::now() - start).count();
        };
        if (!tid)
            mismatch.store(false, std::memory_order_relaxed);
        sync();
        neon();
        matrix();
        if (!mismatch.load(std::memory_order_relaxed) &&
            std::memcmp(ref, candidate, (n / 16) * 256 * sizeof(float)))
            mismatch.store(true, std::memory_order_relaxed);
        sync();
        // The shared decision is only published after every participant
        // has finished the same set of barriers.
        double base[5], test[5];
        for (int i = 0; i < 5; ++i) {
            if (i & 1) {
                test[i] = time(matrix);
                base[i] = time(neon);
            } else {
                base[i] = time(neon);
                test[i] = time(matrix);
            }
        }
        if (!tid) {
            std::sort(base, base + 5);
            std::sort(test, test + 5);
            c.measured = true;
            c.use = !mismatch.load(std::memory_order_relaxed) && test[2] < base[2] * 0.90;
            if (std::getenv("N2_PROFILE"))
                std::fprintf(stderr, "Prompt tile %d tokens: %s (SME/NEON time %.3f)\n", n,
                             c.use ? "SME" : "NEON", test[2] / std::max(1., base[2]));
        }
        sync();
    }

    bool prepare(const ggml_compute_params *p, const Slab *s, const Input *a, int rows, int n, int nb,
                 bool fresh) {
        if (!supported || n < 16 || rows < 128 || nb < 32 || p->nth > 16)
            return false;
        auto &choice = choices[n >= 128 ? 3 : n >= 64 ? 2 : n >= 32 ? 1 : 0];
        if (choice.measured ? !choice.use : (fresh || rows < 1024 || nb < 64))
            return false;
        pack_inputs(a, n, nb, p->ith, p->nth);
        ggml_barrier(p->threadpool);
        if (!choice.measured)
            calibrate(choice, p, s, a, n, nb);
        return choice.use;
    }
};
