#include "qweights.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {
std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open: " + path);
    std::streamsize bytes = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf((size_t)bytes);
    if (bytes && !f.read(reinterpret_cast<char*>(buf.data()), bytes))
        throw std::runtime_error("read failed: " + path);
    return buf;
}
std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + path);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}
}  // namespace

// Shared core: parse a manifest over an already-owned blob. Works identically for the
// native (file) and browser (in-memory ArrayBuffer) paths -- the parser never touches
// the filesystem, so the same trusted code runs in both environments.
void QWeightStore::parse(const std::string& manifest, bool quantized) {
    const uint8_t* base = blob_.data();
    std::istringstream man(manifest);
    std::string line;
    std::getline(man, line);
    std::istringstream head(line);
    int count = 0, group = 0;
    head >> count;
    if (quantized) head >> group;

    index_.clear();
    index_.reserve(count * 2);
    for (int i = 0; i < count; ++i) {
        if (!std::getline(man, line)) throw std::runtime_error("manifest truncated");
        std::istringstream ss(line);
        std::string name;
        QTensor t;
        if (!quantized) {
            int ndim = 0;
            ss >> name >> ndim;
            t.type = QType::F32;
            t.shape.resize(ndim);
            for (int d = 0; d < ndim; ++d) ss >> t.shape[d];
            long long offset = 0, n = 0;
            ss >> offset >> n;
            t.fdata = reinterpret_cast<const float*>(base) + offset;
        } else {
            int code = 0, ndim = 0;
            ss >> name >> code >> ndim;
            t.type = (QType)code;
            t.group = group;
            t.shape.resize(ndim);
            for (int d = 0; d < ndim; ++d) ss >> t.shape[d];
            long long q_off = 0, q_bytes = 0, s_off = 0, s_bytes = 0;
            ss >> q_off >> q_bytes >> s_off >> s_bytes;
            (void)q_bytes; (void)s_bytes;
            if (t.type == QType::F32)
                t.fdata = reinterpret_cast<const float*>(base + q_off);
            else {
                t.qdata  = base + q_off;
                t.scales = reinterpret_cast<const float*>(base + s_off);
            }
        }
        index_[name] = std::move(t);
    }
}

void QWeightStore::load_f32(const std::string& dir) {
    blob_ = read_file(dir + "/weights.bin");
    parse(read_text(dir + "/weights.manifest"), false);
    scheme_ = "fp32";
    std::printf("[weights] fp32: %zu tensors, %.1f MB from %s\n",
                index_.size(), blob_.size() / 1048576.0, dir.c_str());
}

void QWeightStore::load_quant(const std::string& dir, const std::string& tag) {
    blob_ = read_file(dir + "/weights_" + tag + ".bin");
    parse(read_text(dir + "/weights_" + tag + ".manifest"), true);
    scheme_ = (tag == "q8") ? "int8-g32" : "int4-g32";
    std::printf("[weights] %s: %zu tensors, %.1f MB from %s\n",
                tag.c_str(), index_.size(), blob_.size() / 1048576.0, dir.c_str());
}

void QWeightStore::load_memory(const std::string& manifest,
                               std::vector<uint8_t>&& blob,
                               bool quantized, const char* scheme) {
    blob_ = std::move(blob);
    parse(manifest, quantized);
    scheme_ = scheme;
}

const QTensor& QWeightStore::get(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("missing tensor: " + name);
    return it->second;
}
