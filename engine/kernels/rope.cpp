// rope.cpp -- rotary position embedding, non-interleaved (HF/NeoX) variant.
//
// For head_dim d, half = d/2. inv_freq[i] = theta^(-i/half) for i in [0,half).
// At absolute position p: angle_i = p * inv_freq[i].
//   rotate_half(x) = concat(-x[half:], x[:half])
//   x' = x * cos + rotate_half(x) * sin   where cos/sin are [c..c | c..c] of length d.
// Concretely, for the first half (i in [0,half)):
//   x'[i]      = x[i]      * cos(a_i) - x[i+half] * sin(a_i)
//   x'[i+half] = x[i+half] * cos(a_i) + x[i]      * sin(a_i)
// This matches reference/dump_activations.py numpy_attention_core (proven vs HF: 4.5e-8).
#include "kernels.h"
#include <cmath>

void rope(float* x, int rows, int nheads, int head_dim, int pos0, float theta) {
    const int half = head_dim / 2;
    for (int r = 0; r < rows; ++r) {
        const int pos = pos0 + r;
        for (int h = 0; h < nheads; ++h) {
            float* xv = x + ((size_t)r * nheads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float inv_freq = std::pow(theta, -(float)i / (float)half);
                float a = (float)pos * inv_freq;
                float c = std::cos(a), s = std::sin(a);
                float x0 = xv[i];
                float x1 = xv[i + half];
                xv[i]        = x0 * c - x1 * s;
                xv[i + half] = x1 * c + x0 * s;
            }
        }
    }
}
