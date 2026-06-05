// rmsnorm.cpp -- Llama RMSNorm.
// out = x * rsqrt(mean(x^2) + eps) * weight, computed per row over the hidden dim.
// HF computes the statistic in fp32; we accumulate the sum of squares in double for
// numerical stability (well within the fp32 validation tolerance).
#include "kernels.h"
#include <cmath>

void rmsnorm(const float* x, const float* weight, float* out,
             int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * D;
        float* orow = out + (size_t)m * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += (double)xr[d] * (double)xr[d];
        float inv = (float)(1.0 / std::sqrt(ss / D + (double)eps));
        for (int d = 0; d < D; ++d) orow[d] = xr[d] * inv * weight[d];
    }
}
