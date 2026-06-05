// main.cpp -- native CLI for Phase 1 validation and greedy generation.
//
// Usage:
//   nocloud --weights <dir> --ids 504,3575,282,4649,314 [--dump <dir>] [--gen N]
//
// --dump writes per-layer + layer-0 sub-step activations for checker.py.
// --gen N greedily decodes N more tokens (argmax) and prints the id sequence,
// which is compared token-for-token against reference greedy.json.
#include "config.h"
#include "qweights.h"
#include "model.h"
#include "sampler.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sstream>
#include <random>

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(std::stoi(tok));
    }
    return ids;
}

int main(int argc, char** argv) {
    std::string weights_dir = "../reference/artifacts";
    std::string dump_dir = "";
    std::string ids_str = "504,3575,282,4649,314";  // "The capital of France is"
    std::string quant = "";  // "", "q8", or "q4"
    int gen = 0;
    SamplerCfg samp;        // temperature<=0 => greedy (the validation default)
    unsigned seed = 1234;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--weights") && i + 1 < argc) weights_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) ids_str = argv[++i];
        else if (!std::strcmp(argv[i], "--gen") && i + 1 < argc) gen = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--quant") && i + 1 < argc) quant = argv[++i];
        else if (!std::strcmp(argv[i], "--temp") && i + 1 < argc) samp.temperature = std::stof(argv[++i]);
        else if (!std::strcmp(argv[i], "--topk") && i + 1 < argc) samp.top_k = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--topp") && i + 1 < argc) samp.top_p = std::stof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)std::stoul(argv[++i]);
    }
    std::mt19937 rng(seed);

    Config cfg;
    QWeightStore w;
    try {
        if (quant.empty()) w.load_f32(weights_dir);
        else                w.load_quant(weights_dir, quant);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[error] %s\n", e.what());
        return 1;
    }
    std::printf("[main] scheme: %s\n", w.scheme());

    std::vector<int> ids = parse_ids(ids_str);
    std::printf("[main] prompt tokens (%d):", (int)ids.size());
    for (int id : ids) std::printf(" %d", id);
    std::printf("\n");

    Model model(cfg, w);
    model.reset(2048);

    try {
        std::vector<float> logits = model.forward(ids.data(), (int)ids.size(), dump_dir);
        int V = (int)logits.size();
        // Greedy for the first token so --dump/validation stays deterministic.
        int next = sample_greedy(logits.data(), V);
        std::printf("[main] next token after prompt -> %d  (logit %.4f)\n",
                    next, logits[next]);

        if (gen > 0) {
            std::vector<int> out;
            int cur = next;
            for (int s = 0; s < gen; ++s) {
                out.push_back(cur);
                logits = model.forward(&cur, 1);   // decode step, appends to KV cache
                cur = sample(logits.data(), V, samp, rng);
            }
            std::printf("[main] greedy rollout ids (%d):", (int)out.size());
            for (int id : out) std::printf(" %d", id);
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[error] generation stopped: %s\n", e.what());
        return 1;
    }
    return 0;
}
