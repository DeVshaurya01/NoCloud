#include "model.h"
#include "kernels/kernels.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {
void dump_bin(const std::string& dir, const std::string& name,
              const float* data, size_t n) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name + ".bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), n * sizeof(float));
}
std::string layer_name(int L, const char* suffix) {
    return "model.layers." + std::to_string(L) + "." + suffix;
}
}  // namespace

void Model::reset(int max_ctx) {
    max_ctx_ = max_ctx;
    cache_len_ = 0;
    const int kvd = cfg_.kv_dim();
    k_cache_.assign(cfg_.num_layers, std::vector<float>((size_t)max_ctx * kvd, 0.0f));
    v_cache_.assign(cfg_.num_layers, std::vector<float>((size_t)max_ctx * kvd, 0.0f));
}

void Model::layer_forward(int L, float* hidden, int M, int pos0,
                          const std::string& dump_dir) {
    const int H  = cfg_.hidden_size;
    const int QD = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();
    const int I  = cfg_.intermediate;
    const bool dump0 = (!dump_dir.empty() && pos0 == 0 && L == 0);

    const QTensor& Wq = w_.get(layer_name(L, "self_attn.q_proj.weight"));
    const QTensor& Wk = w_.get(layer_name(L, "self_attn.k_proj.weight"));
    const QTensor& Wv = w_.get(layer_name(L, "self_attn.v_proj.weight"));
    const QTensor& Wo = w_.get(layer_name(L, "self_attn.o_proj.weight"));
    const QTensor& Wg = w_.get(layer_name(L, "mlp.gate_proj.weight"));
    const QTensor& Wu = w_.get(layer_name(L, "mlp.up_proj.weight"));
    const QTensor& Wd = w_.get(layer_name(L, "mlp.down_proj.weight"));
    const float* ln1_w = w_.get(layer_name(L, "input_layernorm.weight")).fdata;
    const float* ln2_w = w_.get(layer_name(L, "post_attention_layernorm.weight")).fdata;

    std::vector<float> normed((size_t)M * H);
    std::vector<float> q((size_t)M * QD), k((size_t)M * KVD), v((size_t)M * KVD);
    std::vector<float> attn((size_t)M * QD), proj((size_t)M * H);

    // --- attention block ---
    rmsnorm(hidden, ln1_w, normed.data(), M, H, cfg_.rms_eps);
    if (dump0) dump_bin(dump_dir, "l0_ln1", normed.data(), (size_t)M * H);

    linear(normed.data(), Wq, q.data(), M);
    linear(normed.data(), Wk, k.data(), M);
    linear(normed.data(), Wv, v.data(), M);
    if (dump0) {
        dump_bin(dump_dir, "l0_q", q.data(), (size_t)M * QD);
        dump_bin(dump_dir, "l0_k", k.data(), (size_t)M * KVD);
        dump_bin(dump_dir, "l0_v", v.data(), (size_t)M * KVD);
    }

    rope(q.data(), M, cfg_.num_heads, cfg_.head_dim, pos0, cfg_.rope_theta);
    rope(k.data(), M, cfg_.num_kv_heads, cfg_.head_dim, pos0, cfg_.rope_theta);

    // append K/V to cache
    for (int i = 0; i < M; ++i) {
        std::copy(k.begin() + (size_t)i * KVD, k.begin() + (size_t)(i + 1) * KVD,
                  k_cache_[L].begin() + (size_t)(pos0 + i) * KVD);
        std::copy(v.begin() + (size_t)i * KVD, v.begin() + (size_t)(i + 1) * KVD,
                  v_cache_[L].begin() + (size_t)(pos0 + i) * KVD);
    }
    const int kv_len = pos0 + M;
    attention(q.data(), k_cache_[L].data(), v_cache_[L].data(), attn.data(),
              M, pos0, kv_len, cfg_);
    if (dump0) dump_bin(dump_dir, "l0_attn_in", attn.data(), (size_t)M * QD);

    linear(attn.data(), Wo, proj.data(), M);
    if (dump0) dump_bin(dump_dir, "l0_attn_out", proj.data(), (size_t)M * H);

    for (size_t idx = 0; idx < (size_t)M * H; ++idx) hidden[idx] += proj[idx];

    // --- MLP block (SwiGLU) ---
    rmsnorm(hidden, ln2_w, normed.data(), M, H, cfg_.rms_eps);
    if (dump0) dump_bin(dump_dir, "l0_ln2", normed.data(), (size_t)M * H);

    std::vector<float> gate((size_t)M * I), up((size_t)M * I), act((size_t)M * I);
    linear(normed.data(), Wg, gate.data(), M);
    linear(normed.data(), Wu, up.data(), M);
    if (dump0) {
        dump_bin(dump_dir, "l0_gate", gate.data(), (size_t)M * I);
        dump_bin(dump_dir, "l0_up", up.data(), (size_t)M * I);
    }
    swiglu(gate.data(), up.data(), act.data(), M, I);
    linear(act.data(), Wd, proj.data(), M);
    if (dump0) dump_bin(dump_dir, "l0_down", proj.data(), (size_t)M * H);

    for (size_t idx = 0; idx < (size_t)M * H; ++idx) hidden[idx] += proj[idx];
}

std::vector<float> Model::forward(const int* tokens, int n,
                                  const std::string& dump_dir) {
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const int pos0 = cache_len_;
    if (n <= 0) throw std::runtime_error("forward: need at least 1 token");
    if (pos0 + n > max_ctx_) throw std::runtime_error("context overflow");
    const bool dump = (!dump_dir.empty() && pos0 == 0);

    const QTensor& embed = w_.get("model.embed_tokens.weight");  // [V, H]

    // embedding lookup (dequantize the row when weights are quantized)
    std::vector<float> hidden((size_t)n * H);
    for (int i = 0; i < n; ++i) {
        int tok = tokens[i];
        if (tok < 0 || tok >= V)
            throw std::runtime_error("token id out of range: " + std::to_string(tok));
        dequant_row(embed, tok, hidden.data() + (size_t)i * H);
    }
    if (dump) dump_bin(dump_dir, "embed", hidden.data(), (size_t)n * H);

    for (int L = 0; L < cfg_.num_layers; ++L) {
        layer_forward(L, hidden.data(), n, pos0, dump_dir);
        if (dump)
            dump_bin(dump_dir, "layer" + std::to_string(L) + "_hidden",
                     hidden.data(), (size_t)n * H);
    }
    cache_len_ += n;

    // final norm
    const float* norm_w = w_.get("model.norm.weight").fdata;
    std::vector<float> normed((size_t)n * H);
    rmsnorm(hidden.data(), norm_w, normed.data(), n, H, cfg_.rms_eps);
    if (dump) dump_bin(dump_dir, "final_norm", normed.data(), (size_t)n * H);

    // logits = normed @ embed^T (tied embeddings). For dumping, all rows; else last row.
    if (dump) {
        std::vector<float> all_logits((size_t)n * V);
        linear(normed.data(), embed, all_logits.data(), n);
        dump_bin(dump_dir, "logits", all_logits.data(), (size_t)n * V);
        std::vector<float> last(all_logits.begin() + (size_t)(n - 1) * V,
                                all_logits.end());
        return last;
    }
    std::vector<float> logits(V);
    linear(normed.data() + (size_t)(n - 1) * H, embed, logits.data(), 1);
    return logits;
}
