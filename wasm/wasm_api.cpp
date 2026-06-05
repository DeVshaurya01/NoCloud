// wasm_api.cpp -- the C boundary between the JS host and the C++ engine (Phase 3).
//
// The browser fetches the (quantized) weight blob + manifest, copies them into the
// WASM heap, and calls nc_load() once. Thereafter nc_forward() runs prefill/decode and
// returns a pointer to the logits inside the WASM heap, which JS reads as a Float32Array.
// All the actual math is the same model.cpp / kernels used by the native CLI -- this file
// only marshals memory and owns the singleton engine state.
#include "../engine/config.h"
#include "../engine/qweights.h"
#include "../engine/model.h"
#include "../engine/sampler.h"
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT extern "C"
#endif

namespace {
Config g_cfg;
QWeightStore g_weights;
std::unique_ptr<Model> g_model;
std::vector<float> g_logits;
std::mt19937 g_rng{1234};
bool g_loaded = false;
}  // namespace

// Returns 0 on success, negative on error. quantized=0 -> fp32 manifest, else q8/q4.
// scheme_code: 0=fp32, 1=int8, 2=int4 (purely for the HUD label).
EXPORT int nc_load(const char* manifest, int mlen,
                   const uint8_t* blob, int blen,
                   int quantized, int scheme_code) {
    try {
        std::string man(manifest, manifest + mlen);
        std::vector<uint8_t> bytes(blob, blob + blen);
        const char* scheme = scheme_code == 2 ? "int4-g32"
                           : scheme_code == 1 ? "int8-g32" : "fp32";
        g_weights.load_memory(man, std::move(bytes), quantized != 0, scheme);
        g_model = std::make_unique<Model>(g_cfg, g_weights);
        g_model->reset(2048);
        g_logits.assign(g_cfg.vocab_size, 0.0f);
        g_loaded = true;
        return 0;
    } catch (...) {
        g_loaded = false;
        return -1;
    }
}

EXPORT void nc_reset(int max_ctx) {
    if (g_model) g_model->reset(max_ctx > 0 ? max_ctx : 2048);
}

EXPORT int nc_vocab() { return g_cfg.vocab_size; }
EXPORT int nc_loaded() { return g_loaded ? 1 : 0; }

// Run a forward pass over n tokens (prefill if first call, else decode), append K/V,
// and stash the last-token logits. Returns a pointer to vocab_size floats, or null.
EXPORT const float* nc_forward(const int* tokens, int n) {
    if (!g_model) return nullptr;
    try {
        std::vector<int> ids(tokens, tokens + n);
        g_logits = g_model->forward(ids.data(), n);
        return g_logits.data();
    } catch (...) {
        return nullptr;
    }
}

// Sample the next token id from the most recent logits using the shared C++ sampler.
// temperature <= 0 -> greedy. Deterministic given the seed set via nc_seed().
EXPORT int nc_sample(float temperature, int top_k, float top_p) {
    if (g_logits.empty()) return -1;
    SamplerCfg c; c.temperature = temperature; c.top_k = top_k; c.top_p = top_p;
    return sample(g_logits.data(), (int)g_logits.size(), c, g_rng);
}

EXPORT void nc_seed(unsigned s) { g_rng.seed(s); }
