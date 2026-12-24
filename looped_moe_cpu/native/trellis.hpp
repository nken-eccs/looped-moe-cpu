// CPU implementation of the Neutrino-2 trellis matrix product, 16 output rows at a time.
// Expand the 16-bit states once. The +128 on weights allows an unsigned * signed
// VNNI dot product, corrected exactly once per group of 64 activation values.
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI2__)
#include <immintrin.h>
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
                v |= ((q + 128u) & 255u) << (8*i);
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
    void init(const float * src) {
        float peak = 0;
        for (int i = 0; i < 64; ++i) peak = std::max(peak, std::fabs(src[i]));
        d = peak / 127.f;
        const float inv = peak == 0 ? 0.f : 127.f/peak;
        bias = 0;
        for (int i = 0; i < 16; ++i) {
            unsigned bits = 0;
            for (int k = 0; k < 4; ++k) {
                int v = int(std::nearbyint(src[4*i+k]*inv));
                bias -= 128*v;
                bits |= unsigned(uint8_t(v)) << (8*k);
            }
            std::memcpy(x+i,&bits,4);
        }
    }
};

static inline void product(const int * book, const uint32_t * words, const int rate, int n_tiles,
        const float * scale, int r0, int r1, int count, const float ** x, float ** y) {
    const int groups = 9*n_tiles;
    std::vector<Activation> packed(groups*count);
    for (int i=0; i<count; ++i)
        for (int g=0; g<groups; ++g) packed[g*count+i].init(x[i]+g*64);
    const int nw = (144*rate + 31)/32;
    struct Step { int hi,lo,shift; } step[144];
    for (int t=0; t<144; ++t) {
        int end = (rate & 1)*16 + rate*(t+1);
        int k = (end-1)/32;
        step[t] = {32*(k ? k-1 : nw-1),32*k,32*(k+1)-end};
    }
    struct Sum { __m512 v; };
    std::vector<Sum> sums(count);
    for (int r=r0; r<r1; r+=16) {
        for (int i=0; i<count; ++i) sums[i].v = _mm512_setzero_ps();
        for (int j=0; j<n_tiles; ++j) {
            const uint32_t * tile = words + ((r/32)*n_tiles+j)*nw*32 + r%32;
            for (int b=0; b<9; ++b) {
                __m512i w[16];
                for (int k=0; k<16; ++k) {
                    const Step & s = step[16*b+k];
                    const auto lo = _mm512_loadu_si512(tile+s.lo);
                    const auto hi = _mm512_loadu_si512(tile+s.hi);
                    const auto state = _mm512_shrdv_epi32(lo,hi,_mm512_set1_epi32(s.shift));
                    const auto id = _mm512_and_si512(state,_mm512_set1_epi32(65535));
                    w[k] = _mm512_i32gather_epi32(id, book, 4);
                }
                for (int i=0; i<count; ++i) {
                    const auto & a = packed[(j*9+b)*count+i];
                    auto p = _mm512_set1_epi32(a.bias);
                    auto q = _mm512_setzero_si512();
                    for (int k=0; k<16; k+=2) {
                        p = _mm512_dpbusd_epi32(p,w[k],_mm512_set1_epi32(a.x[k]));
                        q = _mm512_dpbusd_epi32(q,w[k+1],_mm512_set1_epi32(a.x[k+1]));
                    }
                    sums[i].v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(p,q)),_mm512_set1_ps(a.d),sums[i].v);
                }
            }
        }
        const auto d = _mm512_loadu_ps(scale+r);
        for (int i=0; i<count; ++i) _mm512_storeu_ps(y[i]+r,_mm512_mul_ps(sums[i].v,d));
    }
}
}
#endif
