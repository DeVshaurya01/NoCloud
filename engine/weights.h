// weights.h -- load the flat fp32 weight blob + line-based manifest produced by
// reference/convert_weights.py. No external deps; raw fread.
#pragma once
#include <string>
#include <vector>
#include <unordered_map>

struct Tensor {
    const float* data = nullptr;   // points into WeightStore::blob_
    std::vector<int> shape;
    int numel() const {
        int n = 1; for (int d : shape) n *= d; return n;
    }
};

class WeightStore {
public:
    // Loads <dir>/weights.manifest and <dir>/weights.bin. Throws on failure.
    void load(const std::string& dir);

    // Fetch a tensor by exact name (e.g. "model.layers.0.self_attn.q_proj.weight").
    const Tensor& get(const std::string& name) const;
    bool has(const std::string& name) const { return index_.count(name) > 0; }

private:
    std::vector<float> blob_;
    std::unordered_map<std::string, Tensor> index_;
};
