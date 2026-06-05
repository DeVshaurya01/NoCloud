// qweights.h -- unified weight store for fp32 / INT8 / INT4 (Phase 2).
//
// A QTensor is either raw fp32, or group-wise symmetric-quantized along its last
// (in_features / K) axis with one fp32 scale per `group` elements. The model code
// is written against this single abstraction via linear() + dequant_row(), so the
// fp32 path (Phase 1) and the quantized paths share one forward pass.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

enum class QType : int { F32 = 0, Q8 = 1, Q4 = 2 };

struct QTensor {
    QType type = QType::F32;
    std::vector<int> shape;
    const float*   fdata  = nullptr;  // valid iff F32
    const void*    qdata  = nullptr;  // int8_t* (Q8) / uint8_t* packed (Q4)
    const float*   scales = nullptr;  // [rows * cols/group], group-wise
    int group = 0;

    int rows() const { return shape.empty() ? 0 : shape[0]; }
    int cols() const { return shape.size() > 1 ? shape[1] : 1; }
};

class QWeightStore {
public:
    // Phase 1 path: read fp32 weights.bin / weights.manifest, everything F32.
    void load_f32(const std::string& dir);
    // Phase 2 path: read weights_<tag>.bin / weights_<tag>.manifest (tag = q8|q4).
    void load_quant(const std::string& dir, const std::string& tag);
    // Phase 3 path (browser): take ownership of an in-memory blob + manifest text.
    void load_memory(const std::string& manifest, std::vector<uint8_t>&& blob,
                     bool quantized, const char* scheme);

    const QTensor& get(const std::string& name) const;
    bool has(const std::string& name) const { return index_.count(name) > 0; }
    const char* scheme() const { return scheme_; }

private:
    void parse(const std::string& manifest, bool quantized);

    std::vector<uint8_t> blob_;
    std::unordered_map<std::string, QTensor> index_;
    const char* scheme_ = "fp32";
};

// --- dequant.cpp ---
// y[M,N] = x[M,K] @ W[N,K]^T, dispatching on w.type (N = w.rows(), K = w.cols()).
void linear(const float* x, const QTensor& w, float* y, int M);
// Dequantize a single weight row (e.g. an embedding row) into out[cols].
void dequant_row(const QTensor& w, int row, float* out);
