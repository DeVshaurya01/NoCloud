// swiglu.cpp -- SwiGLU activation: elementwise silu(gate) * up.
// silu(x) = x * sigmoid(x) = x / (1 + exp(-x)).
// The full MLP is down_proj( swiglu(gate_proj(x), up_proj(x)) ), wired in model.cpp.
#include "kernels.h"
#include <cmath>

void swiglu(const float* gate, const float* up, float* out, int M, int I) {
    const size_t n = (size_t)M * I;
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}
