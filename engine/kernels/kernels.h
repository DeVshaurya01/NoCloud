// kernels.h -- declarations for the hand-written inference kernels.
// Phase 1: naive, correctness-first (no SIMD). All fp32, row-major.
//
// Convention: activations are row-major [rows, cols]; a PyTorch nn.Linear weight
// is [out_features, in_features] and we compute y = x @ W^T (no transpose stored).
#pragma once
#include "../config.h"
#include <cstdint>
#include <cstddef>

// --- matmul.cpp ---
// y[M,N] = x[M,K] @ W[N,K]^T.  W is row-major [N,K] (PyTorch Linear layout).
void matmul(const float* x, const float* W, float* y, int M, int K, int N);

// --- dequant.cpp (Phase 2) --- fused group-wise symmetric dequant in the inner loop.
void matmul_q8(const float* x, const int8_t* W, const float* scales,
               float* y, int M, int K, int N, int group);
void matmul_q4(const float* x, const uint8_t* W, const float* scales,
               float* y, int M, int K, int N, int group);

// --- rmsnorm.cpp ---
// out[M,D] = (x / sqrt(mean(x^2)+eps)) * weight, per row. weight is [D].
void rmsnorm(const float* x, const float* weight, float* out,
             int M, int D, float eps);

// --- rope.cpp ---
// Apply rotary embedding in place to x[rows, nheads, head_dim], where row r has
// absolute position (pos0 + r). Non-interleaved (HF/NeoX) variant.
void rope(float* x, int rows, int nheads, int head_dim, int pos0, float theta);

// --- attention.cpp ---
// Causal GQA attention for a chunk of `Mq` query rows whose absolute positions are
// q_pos0 .. q_pos0+Mq-1, attending over a K/V cache filled to length `kv_len`.
//   q       : [Mq, num_heads*head_dim]   (already RoPE'd)
//   k_cache : [kv_len, num_kv_heads*head_dim] (already RoPE'd)
//   v_cache : [kv_len, num_kv_heads*head_dim]
//   out     : [Mq, num_heads*head_dim]   (concatenated heads)
void attention(const float* q, const float* k_cache, const float* v_cache,
               float* out, int Mq, int q_pos0, int kv_len, const Config& cfg);

// --- swiglu.cpp ---
// out[M,I] = silu(gate[M,I]) * up[M,I].  silu(x) = x / (1 + exp(-x)).
void swiglu(const float* gate, const float* up, float* out, int M, int I);
