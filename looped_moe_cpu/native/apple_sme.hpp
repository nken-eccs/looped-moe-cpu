#pragma once
#include <stdint.h>

// 16 vectors, each a Q8 block of 32 signed weights and one FP32 scale.
// Consecutive 4-byte slices form one row of the SMOPA operand.
struct alignas(64) N2Panel {
    int8_t bytes[8][64];
    float scale[16];
};

// Only the separately compiled implementation may issue SME instructions.
extern "C" bool n2_panel_product(const N2Panel *x, const N2Panel *w, int blocks, int panels, float *output,
                                 int stride);
