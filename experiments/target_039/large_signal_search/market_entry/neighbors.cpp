#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int Tables = 3;
constexpr int Dimension = 128;
constexpr int BucketLimit = 128;
constexpr int Top = 24;
constexpr int SupportFeatures = 6;
constexpr int TrajectoryFeatures = 6;
constexpr int Features = SupportFeatures + 2 * TrajectoryFeatures + 1;

struct Row {
    uint32_t item;
    uint32_t category;
    uint32_t shows;
    uint32_t mask;
    uint32_t shuffled;
    uint32_t code[Tables];
};

using Vector = std::array<int8_t, Dimension>;

template <typename T>
std::vector<T> read(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() % sizeof(T)) throw std::runtime_error(path);
    std::vector<T> out(f.tellg() / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(T));
    if (!f) throw std::runtime_error(path);
    return out;
}

uint32_t key(const Row& r, int table) {
    return (r.category << 16) | r.code[table];
}

int dot(const Vector& a, const Vector& b) {
    int s = 0;
    for (int i = 0; i < Dimension; ++i) s += int(a[i]) * int(b[i]);
    return s;
}

float inv_norm(const Vector& x) {
    const int squared = dot(x, x);
    return squared ? 1.f / std::sqrt(float(squared)) : 0.f;
}

struct Hit {
    float similarity;
    uint32_t bank;
};

void trajectory(float* out, uint32_t mask, float weight) {
    const bool recent = mask & 3;
    const bool older = mask >> 2;
    const bool intermediate = mask & 28;
    const bool distant = mask >> 5;
    out[0] += weight * (recent && !older);
    out[1] += weight * (!recent && __builtin_popcount(mask) >= 2);
    out[2] += weight * (recent && !intermediate && distant);
    out[3] += weight * float(__builtin_popcount(mask & 3)) /
              float(__builtin_popcount(mask));
    out[4] += weight * (recent && intermediate && distant);
    out[5] += weight * float(__builtin_ctz(mask));
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string root = argv[1];
    const auto bank = read<Row>(root + "/bank.rows");
    const auto query = read<Row>(root + "/query.rows");
    const auto bank_v = read<Vector>(root + "/bank.vec");
    const auto query_v = read<Vector>(root + "/query.vec");
    if (bank.size() != bank_v.size() || query.size() != query_v.size()) return 2;
    std::vector<float> norms(bank.size());
    std::array<std::vector<uint64_t>, Tables> index;
    for (int t = 0; t < Tables; ++t) {
        auto& j = index[t];
        j.reserve(bank.size());
        for (uint32_t i = 0; i < bank.size(); ++i) {
            j.push_back((uint64_t(key(bank[i], t)) << 32) | i);
        }
        std::sort(j.begin(), j.end());
    }
    #pragma omp parallel for
    for (std::size_t i = 0; i < bank.size(); ++i) norms[i] = inv_norm(bank_v[i]);
    std::vector<float> features(query.size() * Features);
    #pragma omp parallel
    {
        std::vector<Hit> matching;
        std::vector<uint32_t> candidates;
        matching.reserve(Tables * BucketLimit);
        candidates.reserve(Tables * BucketLimit);
        #pragma omp for schedule(dynamic, 128)
        for (std::size_t i = 0; i < query.size(); ++i) {
            const auto& row = query[i];
            const float norm = inv_norm(query_v[i]);
            if (!norm) continue;
            auto* f = features.data() + i * Features;
            matching.clear();
            candidates.clear();
            for (int t = 0; t < Tables; ++t) {
                const auto& entries = index[t];
                const uint64_t code = key(row, t);
                const auto start = std::lower_bound(entries.begin(), entries.end(), code << 32);
                const auto end = std::lower_bound(start, entries.end(), (code + 1) << 32);
                const auto n = end - start;
                if (n <= BucketLimit) {
                    for (auto it = start; it < end; ++it) candidates.push_back(uint32_t(*it));
                } else {
                    ++f[Features - 1];
                    const auto stride = double(n) / BucketLimit;
                    const auto shift = ((uint64_t(row.item) * 2654435761 + 29 * t) % 1009) / 1009.;
                    for (int v = 0; v < BucketLimit; ++v) {
                        candidates.push_back(uint32_t(start[int((v + shift) * stride)]));
                    }
                }
            }
            std::sort(candidates.begin(), candidates.end());
            const auto end = std::unique(candidates.begin(), candidates.end());
            for (auto it = candidates.begin(); it < end; ++it) {
                const uint32_t j = *it;
                if (bank[j].item == row.item) continue;
                const float cosine = dot(query_v[i], bank_v[j]) * norms[j] * norm;
                if (cosine >= 0.80f) matching.push_back({cosine, j});
            }
            f[0] = matching.size();
            if (matching.empty()) continue;
            const int keep = std::min<int>(Top, matching.size());
            const auto better = [](const Hit& a, const Hit& b) {
                return a.similarity > b.similarity ||
                       (a.similarity == b.similarity && a.bank < b.bank);
            };
            std::partial_sort(matching.begin(), matching.begin() + keep, matching.end(), better);
            f[1] = matching.front().similarity;
            float total = 0;
            for (int n = 0; n < keep; ++n) {
                const float sim = matching[n].similarity;
                const auto& donor = bank[matching[n].bank];
                const float w = std::exp(10 * (sim - 0.8f));
                total += w;
                f[2] += w * sim;
                f[3] += w * std::log1p(donor.shows);
                f[4] += w * __builtin_popcount(donor.mask);
                f[5] += sim >= 0.91f;
                trajectory(f + SupportFeatures, donor.mask, w);
                trajectory(f + SupportFeatures + TrajectoryFeatures, donor.shuffled, w);
            }
            for (int k = 2; k <= 4; ++k) f[k] /= total;
            for (int k = SupportFeatures; k < Features - 1; ++k) f[k] /= total;
        }
    }
    std::ofstream out(root + "/features.f32", std::ios::binary);
    out.write(reinterpret_cast<const char*>(features.data()), features.size() * sizeof(float));
    return out ? 0 : 3;
}
