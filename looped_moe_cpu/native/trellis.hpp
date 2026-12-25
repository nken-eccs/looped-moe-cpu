#pragma once
#include "packed.hpp"
#include <cstring>
namespace n2 {
struct Book {
    alignas(64) int entry[65536];
    int8_t original[4096];
    bool loaded = false;
    void prepare(const int8_t * src) {
        if (loaded && !std::memcmp(src, original, sizeof original)) return;
        std::memcpy(original, src, sizeof original);
        for (int s = 0; s < 65536; ++s) {
            unsigned m = s;
            m = ((m ^ (m >> 8)) * 0x88B5u) & 65535;
            m = ((m ^ (m >> 7)) * 0xDB2Du) & 65535;
            m ^= m >> 9;
            unsigned v = 0;
            for (int i = 0; i < 4; ++i) {
                int q = src[4*(m & 1023) + ((i + (m >> 14)) & 3)];
                if ((m >> (10 + i)) & 1) q = -q;
                v |= ((q + unsigned(packed::center)) & 255u) << (8*i);
            }
            std::memcpy(entry + s, &v, 4);
        }
        loaded = true;
    }
};
struct Activation {
    int x[16];
    int bias;
    float d;
};
} // namespace n2
