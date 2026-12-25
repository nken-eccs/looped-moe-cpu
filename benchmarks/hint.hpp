template <int Ahead> static void hint_rows(int nt, const float *scale, int first, int last, const Work &w) {
    constexpr int N = 1;
    const int groups = nt * 9;
    for (int r = first; r < last; r += 8) {
        const auto src = w.stored + (r / 4) * groups * 16;
        float32x4_t lo[N] = {}, hi[N] = {};
        for (int g = 0; g < groups; ++g) {
            if (g+Ahead < groups) {
                __builtin_prefetch(src + (g+Ahead)*16, 0, 3);
                __builtin_prefetch(src + (g+Ahead)*16+8, 0, 3);
                __builtin_prefetch(src + (g+groups+Ahead)*16, 0, 3);
                __builtin_prefetch(src + (g+groups+Ahead)*16+8, 0, 3);
            }
#pragma clang loop unroll(full)
            for (int t = 0; t < N; ++t) {
                const auto &a = w.list[t].input[g];
                auto v = packed::dot<16>(src + g * 16, a.x, 0);
                auto u = packed::dot<16>(src + (groups + g) * 16, a.x, 0);
                lo[t] = vfmaq_n_f32(lo[t], v, a.d);
                hi[t] = vfmaq_n_f32(hi[t], u, a.d);
            }
        }
        for (int t = 0; t < N; ++t) {
            vst1q_f32(w.list[t].output + r, vmulq_f32(lo[t], vld1q_f32(scale + r)));
            vst1q_f32(w.list[t].output + r + 4, vmulq_f32(hi[t], vld1q_f32(scale + r + 4)));
        }
    }
}
