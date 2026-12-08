// Exact audience-set overlap after restricting to disjoint, earlier viewers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Exposure {
    int viewer;
    int item;
    int feed;
    int state;
};
struct Query { int item; int category; };
struct Count { int both = 0, cross = 0, risk = 0, panels = 0, cross_panels = 0; };
struct Neighbor {
    int item = -1, degree = 0, both = 0, cross = 0, risk = 0, head = 0, reached = 0;
};
constexpr int Top = 4;
struct Summary {
    int degree = 0, head = 0, reached = 0, aliases = 0, across = 0, above75 = 0, identical = 0;
    std::array<Neighbor, Top> broad;
    std::array<Neighbor, Top> strict;
};
struct Row {
    int query, item, degree, both, cross, risk, head, reached, strict;
};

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

int panel(uint32_t uid) {
    uid ^= uid >> 16;
    uid *= uint32_t(0x7feb352d);
    uid ^= uid >> 15;
    uid *= uint32_t(0x846ca68b);
    uid ^= uid >> 16;
    return 1 << (uid & 1);
}

int category(const Exposure& v) { return (v.state & 255) / 4; }
int last(const Exposure& v) { return v.state >> 8; }

void retain(std::array<Neighbor, Top>& a, Neighbor b, int source) {
    const auto better = [source](const Neighbor& x, const Neighbor& y) {
        if (x.item < 0 || y.item < 0) return x.item >= 0;
        const int64_t xx = int64_t(x.both) * (source + y.degree - y.both);
        const int64_t yy = int64_t(y.both) * (source + x.degree - x.both);
        if (xx != yy) return xx > yy;
        if (x.cross != y.cross) return x.cross > y.cross;
        if (x.risk != y.risk) return x.risk > y.risk;
        return x.item < y.item;
    };
    for (auto& i : a) if (better(b, i)) std::swap(b, i);
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string root = argv[1];
    auto views = read<Exposure>(root + "/views.bin");
    const auto users = read<int>(root + "/users.bin");
    const auto query = read<Query>(root + "/query.bin");
    std::cout << "Read " << views.size() << " exposures\n" << std::flush;
    std::sort(views.begin(), views.end(), [](const Exposure& a, const Exposure& b) {
        if (a.viewer != b.viewer) return a.viewer < b.viewer;
        if (a.item != b.item) return a.item < b.item;
        return a.feed < b.feed;
    });
    std::size_t unique = 0;
    int maxitem = query.back().item;
    std::vector<int> offset(users.size() + 1);
    for (std::size_t at = 0; at < views.size();) {
        auto short_edge = views[at];
        const int cat = category(short_edge);
        int end = short_edge.feed;
        int flags = short_edge.state & 3;
        bool valid = true;
        std::size_t next = at + 1;
        for (; next < views.size() && views[next].viewer == short_edge.viewer &&
               views[next].item == short_edge.item; ++next) {
            end = views[next].feed;
            flags |= views[next].state & 3;
            valid &= cat == category(views[next]);
        }
        if (end >= (1 << 23) || short_edge.viewer < 0 ||
            short_edge.viewer >= int(users.size()) || short_edge.item <= 0) {
            throw std::runtime_error("Invalid packed exposure");
        }
        short_edge.state = ((valid ? end : 0) << 8) | (valid ? cat * 4 + flags : 255);
        if (valid) {
            maxitem = std::max(maxitem, short_edge.item);
            views[unique++] = short_edge;
            ++offset[short_edge.viewer + 1];
        }
        at = next;
    }
    views.resize(unique);
    for (std::size_t i = 1; i < offset.size(); ++i) offset[i] += offset[i-1];
    std::vector<int> degree(maxitem + 1), reached(maxitem + 1), head(maxitem + 1);
    std::vector<int> query_index(maxitem + 1, -1);
    std::vector<int> query_offset(query.size() + 1);
    for (std::size_t i = 0; i < query.size(); ++i) query_index[query[i].item] = i;
    for (const auto& v : views) {
        ++degree[v.item];
        reached[v.item] += (v.state & 1) != 0;
        head[v.item] += (v.state & 2) != 0;
        const int q = query_index[v.item];
        if (q >= 0 && query[q].category == category(v)) ++query_offset[q+1];
    }
    for (std::size_t i = 1; i < query_offset.size(); ++i) query_offset[i] += query_offset[i-1];
    std::vector<int> query_view(query_offset.back());
    auto write = query_offset;
    for (std::size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        const int q = query_index[v.item];
        if (q >= 0 && query[q].category == category(v)) query_view[write[q]++] = i;
    }
    std::vector<int>().swap(query_index);
    std::vector<Summary> result(query.size());
    std::cout << "Distinct listing/viewer pairs " << views.size()
              << ", query views " << query_view.size() << "\n" << std::flush;
    #pragma omp parallel
    {
        std::unordered_map<int, Count> hits;
        #pragma omp for schedule(dynamic, 64)
        for (std::size_t q = 0; q < query.size(); ++q) {
            const auto& ask = query[q];
            auto& ans = result[q];
            const int n = degree[ask.item];
            ans.degree = n;
            ans.reached = reached[ask.item];
            ans.head = head[ask.item];
            if (n < 2 || query_offset[q+1] - query_offset[q] < 2) continue;
            hits.clear();
            for (int j = query_offset[q]; j < query_offset[q+1]; ++j) {
                const auto& anchor = views[query_view[j]];
                const int p = panel(users[anchor.viewer]);
                for (int k = offset[anchor.viewer]; k < offset[anchor.viewer + 1]; ++k) {
                    const auto& v = views[k];
                    if (v.item == ask.item || category(v) != ask.category) continue;
                    const int d = degree[v.item];
                    // Necessary given a half-overlap threshold and two independent viewers.
                    if (d < 2 || 2*d < n || 2*n < d) continue;
                    auto& h = hits[v.item];
                    ++h.both;
                    h.panels |= p;
                    h.risk += (v.state & anchor.state & 1) != 0;
                    const bool cross = v.feed != anchor.feed || last(v) != last(anchor) ||
                                       last(v) != v.feed;
                    if (cross) { ++h.cross; h.cross_panels |= p; }
                }
            }
            for (const auto& [item, h] : hits) {
                const int d = degree[item];
                if (h.panels != 3 || 3*h.both < n+d) continue;
                ++ans.aliases;
                if (7*h.both >= 3*(n+d)) ++ans.above75;
                if (2*h.both == n+d) ++ans.identical;
                Neighbor v{item, d, h.both, h.cross, h.risk, head[item], reached[item]};
                retain(ans.broad, v, n);
                if (h.cross_panels == 3) {
                    ++ans.across;
                    retain(ans.strict, v, n);
                }
            }
        }
    }
    std::ofstream features(root + "/items.bin", std::ios::binary);
    std::ofstream aliases(root + "/aliases.bin", std::ios::binary);
    int64_t broad = 0, strict = 0;
    for (std::size_t q = 0; q < query.size(); ++q) {
        const auto& a = result[q];
        const int common[] = {query[q].item, query[q].category, a.degree, a.head, a.reached,
                              a.aliases, a.across, a.above75, a.identical};
        features.write(reinterpret_cast<const char*>(common), sizeof(common));
        broad += a.aliases;
        strict += a.across;
        for (int arm = 0; arm < 2; ++arm) {
            for (const auto& n : (arm == 0 ? a.broad : a.strict)) {
                if (n.item < 0) continue;
                const Row row{query[q].item, n.item, n.degree, n.both, n.cross, n.risk, n.head,
                              n.reached, arm};
                aliases.write(reinterpret_cast<const char*>(&row), sizeof(row));
            }
        }
    }
    std::cout << "Graph matched " << broad << " pairs, " << strict << " across separate feeds\n";
    return features && aliases ? 0 : 2;
}
