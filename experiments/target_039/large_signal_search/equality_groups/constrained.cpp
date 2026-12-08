// Merge repeatedly matching items only if their existing groups agree for shared buyers.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Table = std::unordered_map<int32_t, int32_t>;

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const int n = std::stoi(argv[1]);
    std::vector<Table> evidence(n);
    std::vector<int32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int x) {
        while (x != parent[x]) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    std::ifstream source(argv[2], std::ios::binary);
    int32_t obs[3];
    while (source.read(reinterpret_cast<char*>(obs), sizeof(obs))) {
        auto [it, added] = evidence.at(obs[0]).try_emplace(obs[1], obs[2]);
        if (!added && it->second != obs[2]) it->second = -1;
    }
    if (!source.eof() || source.gcount() != 0) return 3;
    std::ifstream edges(argv[3], std::ios::binary);
    std::unordered_set<uint64_t> rejected;
    int32_t edge[2];
    int merged = 0;
    while (edges.read(reinterpret_cast<char*>(edge), sizeof(edge))) {
        int a = root(edge[0]), b = root(edge[1]);
        if (a == b) continue;
        const auto key = (static_cast<uint64_t>(std::min(a,b)) << 32) | std::max(a,b);
        if (rejected.count(key)) continue;
        if (evidence[a].size() < evidence[b].size()) std::swap(a,b);
        auto &large = evidence[a], &small = evidence[b];
        int same = 0, diff = 0;
        for (const auto& [feed, value] : small) {
            const auto it = large.find(feed);
            if (it == large.end() || it->second < 0 || value < 0) continue;
            if (it->second == value) ++same;
            else ++diff;
            if (diff >= 8 && diff * 10 > same) break;
        }
        if (diff * 100 > same + diff) {
            if (diff >= 4 && diff * 5 > same) rejected.insert(key);
            continue;
        }
        for (const auto& [feed, value] : small) {
            auto [it, added] = large.try_emplace(feed,value);
            if (!added && it->second != value) it->second = -1;
        }
        Table{}.swap(small);
        parent[b] = a;
        ++merged;
    }
    if (!edges.eof() || edges.gcount() != 0) return 4;
    for (int i = 0; i < n; ++i) parent[i] = root(i);
    std::ofstream result(argv[4],std::ios::binary);
    result.write(reinterpret_cast<const char*>(parent.data()), n * sizeof(int32_t));
    std::cout << "Merged " << merged << " core pairs, retained " << rejected.size() << " conflicts\n";
    return result.good() ? 0 : 5;
}
