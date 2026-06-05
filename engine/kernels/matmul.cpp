// matmul.cpp -- the heart of the engine.
// y[M,N] = x[M,K] @ W[N,K]^T  ->  y[m,n] = sum_k x[m,k] * W[n,k].
// W rows are contiguous (PyTorch Linear [out,in]), so the inner dot product walks
// x[m,:] and W[n,:] sequentially -- cache-friendly, and unit-stride for SIMD.
//
// Two builds share this source: native uses the scalar reference loop; the Emscripten
// build (-msimd128) uses the wasm_f32x4 path below -- 4 fp32 multiply-accumulates per
// step with 4 independent accumulators to hide FMA latency. The scalar tail handles
// any K not divisible by 16.
#include "kernels.h"
#include "simd.h"

void matmul(const float* x, const float* W, float* y, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        const float* xrow = x + (size_t)m * K;
        float* yrow = y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const float* wrow = W + (size_t)n * K;
#ifdef __wasm_simd128__
            v128_t a0 = wasm_f32x4_const_splat(0.0f), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(
                        wasm_v128_load(xrow + k),      wasm_v128_load(wrow + k)));
                a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(
                        wasm_v128_load(xrow + k + 4),  wasm_v128_load(wrow + k + 4)));
                a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(
                        wasm_v128_load(xrow + k + 8),  wasm_v128_load(wrow + k + 8)));
                a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(
                        wasm_v128_load(xrow + k + 12), wasm_v128_load(wrow + k + 12)));
            }
            float acc = nc_hsum_f32x4(wasm_f32x4_add(wasm_f32x4_add(a0, a1),
                                                     wasm_f32x4_add(a2, a3)));
            for (; k < K; ++k) acc += xrow[k] * wrow[k];
#else
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += xrow[k] * wrow[k];
#endif
            yrow[n] = acc;
        }
    }
}
