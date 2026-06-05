// config.h -- SmolLM2-135M architecture constants (see reference/model_config.md).
// Every kernel depends on these exact numbers. Guessing here is the #1 silent bug.
#pragma once
#include <cmath>

struct Config {
    int hidden_size      = 576;
    int num_layers       = 30;
    int num_heads        = 9;     // query heads
    int num_kv_heads     = 3;     // GQA: each KV head serves num_heads/num_kv_heads queries
    int head_dim         = 64;    // hidden_size / num_heads
    int intermediate     = 1536;  // SwiGLU inner dim
    int vocab_size       = 49152;
    int max_pos          = 8192;
    float rope_theta     = 100000.0f;
    float rms_eps        = 1e-5f;
    bool tied_embeddings = true;  // LM head reuses embed_tokens.weight

    int q_dim()  const { return num_heads * head_dim; }     // 576
    int kv_dim() const { return num_kv_heads * head_dim; }  // 192
    int n_rep()  const { return num_heads / num_kv_heads; } // 3
    float attn_scale() const { return 1.0f / std::sqrt((float)head_dim); }
};
