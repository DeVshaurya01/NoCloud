// dequant.cpp -- Phase 2 quantized matmul (fused dequant in the inner loop).
//
// Weights are group-wise symmetric quantized along K: W[n,k] ~= q[n,k] * scale[n, k/group].
// We never materialize a dequantized weight matrix; the scale is applied once per group
// of `group` accumulated products. During decode (M=1) this is a GEMV whose cost is
// dominated by streaming the quantized weights from memory -- which is exactly why the
// INT4 path is faster despite the extra unpack: ~8x less weight traffic.
#include "../qweights.h"
#include "kernels.h"
#include "simd.h"
#include <cstdint>
#include <cstring>

// y[M,N] = x[M,K] @ Wq8[N,K]^T, per-group fp32 scales [N, K/group].
// SIMD path widens 16 int8 weights -> four f32x4 lanes, multiply-accumulates against
// the fp32 activations, and applies the group scale once per `group` elements.
void matmul_q8(const float* x, const int8_t* W, const float* scales,
               float* y, int M, int K, int N, int group) {
    const int ng = K / group;
    for (int m = 0; m < M; ++m) {
        const float* xrow = x + (size_t)m * K;
        float* yrow = y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const int8_t* wrow = W + (size_t)n * K;
            const float*  srow = scales + (size_t)n * ng;
            float acc = 0.0f;
            int k = 0;
            for (int g = 0; g < ng; ++g) {
                float ga = 0.0f;
                int gj = 0;
#ifdef __wasm_simd128__
                v128_t va = wasm_f32x4_const_splat(0.0f);
                for (; gj + 16 <= group; gj += 16, k += 16) {
                    v128_t wb = wasm_v128_load(wrow + k);            // 16 int8
                    v128_t lo = wasm_i16x8_extend_low_i8x16(wb);
                    v128_t hi = wasm_i16x8_extend_high_i8x16(wb);
                    v128_t w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo));
                    v128_t w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo));
                    v128_t w2 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi));
                    v128_t w3 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi));
                    va = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_v128_load(xrow + k), w0));
                    va = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_v128_load(xrow + k + 4), w1));
                    va = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_v128_load(xrow + k + 8), w2));
                    va = wasm_f32x4_add(va, wasm_f32x4_mul(wasm_v128_load(xrow + k + 12), w3));
                }
                ga += nc_hsum_f32x4(va);
#endif
                for (; gj < group; ++gj, ++k)
                    ga += xrow[k] * (float)wrow[k];
                acc += ga * srow[g];
            }
            yrow[n] = acc;
        }
    }
}

// y[M,N] = x[M,K] @ Wq4[N,K]^T. Wq4 is packed nibbles (two signed 4-bit values per
// byte, row-major over the flattened [N,K]); K is a multiple of group (even), so each
// row begins on a byte boundary. Low nibble = even k, high nibble = odd k.
void matmul_q4(const float* x, const uint8_t* W, const float* scales,
               float* y, int M, int K, int N, int group) {
    const int ng = K / group;
    const size_t row_bytes = (size_t)K / 2;
    for (int m = 0; m < M; ++m) {
        const float* xrow = x + (size_t)m * K;
        float* yrow = y + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wrow = W + (size_t)n * row_bytes;
            const float*   srow = scales + (size_t)n * ng;
            float acc = 0.0f;
            int k = 0;
            for (int g = 0; g < ng; ++g) {
                float ga = 0.0f;
                for (int j = 0; j < group; j += 2, k += 2) {
                    uint8_t b = wrow[k >> 1];
                    int lo = (int)(b & 0x0F); if (lo & 0x08) lo -= 16;  // sign-extend
                    int hi = (int)(b >> 4);   if (hi & 0x08) hi -= 16;
                    ga += xrow[k] * (float)lo + xrow[k + 1] * (float)hi;
                }
                acc += ga * srow[g];
            }
            yrow[n] = acc;
        }
    }
}

void linear(const float* x, const QTensor& w, float* y, int M) {
    const int N = w.rows();   // out_features
    const int K = w.cols();   // in_features
    switch (w.type) {
        case QType::F32:
            matmul(x, w.fdata, y, M, K, N);
            break;
        case QType::Q8:
            matmul_q8(x, (const int8_t*)w.qdata, w.scales, y, M, K, N, w.group);
            break;
        case QType::Q4:
            matmul_q4(x, (const uint8_t*)w.qdata, w.scales, y, M, K, N, w.group);
            break;
    }
}

void dequant_row(const QTensor& w, int row, float* out) {
    const int K = w.cols();
    const int ng = w.group ? K / w.group : 0;
    if (w.type == QType::F32) {
        std::memcpy(out, w.fdata + (size_t)row * K, (size_t)K * sizeof(float));
        return;
    }
    const float* srow = w.scales + (size_t)row * ng;
    if (w.type == QType::Q8) {
        const int8_t* wrow = (const int8_t*)w.qdata + (size_t)row * K;
        for (int k = 0; k < K; ++k) out[k] = (float)wrow[k] * srow[k / w.group];
    } else {  // Q4
        const uint8_t* wrow = (const uint8_t*)w.qdata + (size_t)row * (K / 2);
        for (int k = 0; k < K; k += 2) {
            uint8_t b = wrow[k >> 1];
            int lo = (int)(b & 0x0F); if (lo & 0x08) lo -= 16;
            int hi = (int)(b >> 4);   if (hi & 0x08) hi -= 16;
            float s = srow[k / w.group];
            out[k]     = (float)lo * s;
            out[k + 1] = (float)hi * s;
        }
    }
}
