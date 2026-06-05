// sampler.cpp -- token selection from a logits vector.
//
// greedy (argmax) is the validation path (deterministic, matches HF). temperature +
// top-k + top-p (nucleus) give controllable sampling for the interactive UI. The same
// logic is mirrored in JS for the browser; this native version keeps the CLI honest.
#include "sampler.h"
#include <algorithm>
#include <cmath>
#include <numeric>

int sample_greedy(const float* logits, int n) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; ++i)
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}

int sample(const float* logits, int n, const SamplerCfg& c, std::mt19937& rng) {
    if (c.temperature <= 0.0f) return sample_greedy(logits, n);

    // Candidate set: indices sorted by logit desc, truncated to top_k.
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    int k = (c.top_k > 0 && c.top_k < n) ? c.top_k : n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(k);

    // Softmax over the candidates with temperature, in stable max-subtracted form.
    float maxl = logits[idx[0]];
    std::vector<float> prob(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float p = std::exp((logits[idx[i]] - maxl) / c.temperature);
        prob[i] = p;
        sum += p;
    }
    for (float& p : prob) p /= sum;

    // top-p (nucleus): keep the smallest prefix whose cumulative prob >= top_p.
    int m = k;
    if (c.top_p > 0.0f && c.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += prob[i];
            if (cum >= c.top_p) { m = i + 1; break; }
        }
    }

    // Renormalize the kept prefix and sample from it.
    float psum = 0.0f;
    for (int i = 0; i < m; ++i) psum += prob[i];
    std::uniform_real_distribution<float> dist(0.0f, psum);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < m; ++i) {
        acc += prob[i];
        if (r <= acc) return idx[i];
    }
    return idx[m - 1];
}
