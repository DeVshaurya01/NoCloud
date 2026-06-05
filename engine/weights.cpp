#include "weights.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

void WeightStore::load(const std::string& dir) {
    const std::string man_path = dir + "/weights.manifest";
    const std::string bin_path = dir + "/weights.bin";

    std::ifstream man(man_path);
    if (!man) throw std::runtime_error("cannot open manifest: " + man_path);

    int count = 0;
    man >> count;
    std::string line;
    std::getline(man, line);  // consume rest of first line

    // First pass: parse manifest into records, track total floats.
    struct Rec { std::string name; std::vector<int> shape; long long offset, n; };
    std::vector<Rec> recs;
    recs.reserve(count);
    long long max_end = 0;
    for (int i = 0; i < count; ++i) {
        if (!std::getline(man, line)) throw std::runtime_error("manifest truncated");
        std::istringstream ss(line);
        Rec r;
        int ndim = 0;
        ss >> r.name >> ndim;
        r.shape.resize(ndim);
        for (int d = 0; d < ndim; ++d) ss >> r.shape[d];
        ss >> r.offset >> r.n;
        if (!ss) throw std::runtime_error("manifest parse error on: " + line);
        max_end = std::max(max_end, r.offset + r.n);
        recs.push_back(std::move(r));
    }

    // Load the raw blob.
    std::ifstream bin(bin_path, std::ios::binary | std::ios::ate);
    if (!bin) throw std::runtime_error("cannot open weights.bin: " + bin_path);
    std::streamsize bytes = bin.tellg();
    bin.seekg(0);
    long long floats = bytes / (long long)sizeof(float);
    if (floats < max_end)
        throw std::runtime_error("weights.bin smaller than manifest expects");
    blob_.resize(floats);
    if (!bin.read(reinterpret_cast<char*>(blob_.data()), bytes))
        throw std::runtime_error("failed reading weights.bin");

    // Build index now that blob_ is stable.
    for (auto& r : recs) {
        Tensor t;
        t.data = blob_.data() + r.offset;
        t.shape = r.shape;
        index_[r.name] = t;
    }
    std::printf("[weights] loaded %d tensors, %lld floats (%.1f MB) from %s\n",
                count, floats, floats * 4.0 / (1024 * 1024), dir.c_str());
}

const Tensor& WeightStore::get(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("missing tensor: " + name);
    return it->second;
}
