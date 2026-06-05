// attention.cpp -- causal, grouped-query (GQA) scaled-dot-product attention.
//
// Query head h reads KV head (h / n_rep), where n_rep = num_heads / num_kv_heads.
// Query at absolute position p attends to all cache positions j <= p (causal).
// Softmax is computed in the numerically stable max-subtracted form.
#include "kernels.h"
#include <cmath>
#include <vector>

void attention(const float* q, const float* k_cache, const float* v_cache,
               float* out, int Mq, int q_pos0, int kv_len, const Config& cfg) {
    const int H  = cfg.num_heads;
    const int HD = cfg.head_dim;
    const int KVD = cfg.kv_dim();      // num_kv_heads * head_dim
    const int QD  = cfg.q_dim();       // num_heads * head_dim
    const int n_rep = cfg.n_rep();
    const float scale = cfg.attn_scale();

    std::vector<float> scores(kv_len);

    for (int m = 0; m < Mq; ++m) {
        const int qpos = q_pos0 + m;
        const float* qrow = q + (size_t)m * QD;
        float* orow = out + (size_t)m * QD;
        for (int h = 0; h < H; ++h) {
            const int kv = h / n_rep;
            const float* qh = qrow + h * HD;
            const int last = qpos;             // attend to 0..qpos inclusive
            // scores
            float maxs = -INFINITY;
            for (int j = 0; j <= last; ++j) {
                const float* kh = k_cache + (size_t)j * KVD + kv * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
                dot *= scale;
                scores[j] = dot;
                if (dot > maxs) maxs = dot;
            }
            // softmax
            float sum = 0.0f;
            for (int j = 0; j <= last; ++j) {
                float e = std::exp(scores[j] - maxs);
                scores[j] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            // weighted sum of V
            float* oh = orow + h * HD;
            for (int d = 0; d < HD; ++d) oh[d] = 0.0f;
            for (int j = 0; j <= last; ++j) {
                float w = scores[j] * inv;
                const float* vh = v_cache + (size_t)j * KVD + kv * HD;
                for (int d = 0; d < HD; ++d) oh[d] += w * vh[d];
            }
        }
    }
}
