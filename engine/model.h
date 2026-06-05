// model.h -- forward-pass orchestration + KV cache for SmolLM2-135M.
#pragma once
#include "config.h"
#include "qweights.h"
#include <string>
#include <vector>

class Model {
public:
    Model(const Config& cfg, const QWeightStore& w) : cfg_(cfg), w_(w) {}

    // Reset KV cache and allocate for up to max_ctx tokens.
    void reset(int max_ctx);

    // Process `n` new tokens starting at the current cache length, append their K/V,
    // and return the logits for the LAST processed token. [vocab] (owned by caller-copy).
    // If dump_dir is non-empty AND this is the first call from position 0, per-layer and
    // layer-0 sub-step activations are written there (golden-reference validation).
    std::vector<float> forward(const int* tokens, int n,
                               const std::string& dump_dir = "");

    const Config& cfg() const { return cfg_; }

private:
    const Config& cfg_;
    const QWeightStore& w_;

    int max_ctx_ = 0;
    int cache_len_ = 0;                       // tokens currently in cache
    std::vector<std::vector<float>> k_cache_; // [layer][max_ctx * kv_dim]
    std::vector<std::vector<float>> v_cache_; // [layer][max_ctx * kv_dim]

    void layer_forward(int L, float* hidden, int M, int pos0,
                       const std::string& dump_dir);
};
