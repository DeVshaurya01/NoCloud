// sampler.h -- logits -> next token id.
#pragma once
#include <random>
#include <vector>

struct SamplerCfg {
    float temperature = 0.0f;  // <= 0 => greedy/argmax
    int   top_k       = 0;     // 0 => no cap
    float top_p       = 1.0f;  // 1 => disabled
};

int sample_greedy(const float* logits, int n);
int sample(const float* logits, int n, const SamplerCfg& c, std::mt19937& rng);
