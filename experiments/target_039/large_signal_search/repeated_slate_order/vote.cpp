#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Exposure {
    int doc;
    float actual, mu, usual, permuted;
};
struct Row { int query, term; };
struct Match { int candidate, record, next; };
struct Pair {
    int left, right, donors;
    float real, sham, usual;
};
struct Vote {
    std::array<float, 4> sum{}, weight{};
};

template<typename T>
std::vector<T> read_records(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file || file.tellg() % sizeof(T)) throw std::runtime_error(path);
    std::vector<T> records(file.tellg() / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(records.data()), records.size() * sizeof(T));
    if (!file) throw std::runtime_error(path);
    return records;
}

void add(Vote& vote, float residual, float precedence, float weight, bool multiple, float separation) {
    float values[] = {residual, precedence, precedence, residual};
    float weights[] = {weight, weight, multiple ? weight : 0.f, weight * std::exp(-separation / .12f)};
    for (int k = 0; k < 4; ++k) {
        vote.sum[k] += weights[k] * values[k];
        vote.weight[k] += weights[k];
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = std::string(argv[1]) + "/";
    auto history = read_records<Exposure>(path + "postings.bin");
    auto offset = read_records<int>(path + "offset.bin");
    auto query = read_records<Row>(path + "query.bin");
    int maxdoc = 0;
    for (const auto& item : history) maxdoc = std::max(maxdoc, item.doc);
    std::vector<int> head(maxdoc + 1, -1), touched, found;
    std::vector<Match> matches;
    std::ofstream out(path + "vote.partial", std::ios::binary);
    std::ofstream pairs(path + "pairs.partial", std::ios::binary);

    for (int start = 0, end; start < int(query.size()); start = end) {
        end = start + 1;
        while (end < int(query.size()) && query[end].query == query[start].query) ++end;
        const int size = end - start;
        std::vector<Vote> votes[2] = {std::vector<Vote>(size), std::vector<Vote>(size)};
        std::map<std::pair<int, int>, Pair> compared;
        for (int j = 0; j < size; ++j) {
            int term = query[start + j].term;
            if (term < 0 || offset[term + 1] - offset[term] > 3000) continue;
            for (int k = offset[term]; k < offset[term + 1]; ++k) {
                int doc = history[k].doc;
                if (head[doc] < 0) touched.push_back(doc);
                matches.push_back({j, k, head[doc]});
                head[doc] = int(matches.size()) - 1;
            }
        }

        std::vector<int> support(size), triples(size);
        for (int doc : touched) {
            for (int z = head[doc]; z >= 0; z = matches[z].next) found.push_back(z);
            head[doc] = -1;
            int shared = int(found.size());
            if (shared >= 2) {
                for (int z : found) {
                    int j = matches[z].candidate;
                    ++support[j];
                    if (shared >= 3) ++triples[j];
                }
                for (int k = 0; k < shared; ++k) {
                    for (int l = k + 1; l < shared; ++l) {
                        const auto &left = matches[found[k]], &right = matches[found[l]];
                        const auto &u = history[left.record], &v = history[right.record];
                        float expected = u.usual - v.usual;
                        float weight = 1.f / (shared - 1);
                        auto key = std::minmax(left.candidate, right.candidate);
                        auto& pair = compared[key];
                        pair.left = start + key.first;
                        pair.right = start + key.second;
                        ++pair.donors;
                        float orient = left.candidate == key.first ? 1.f : -1.f;
                        pair.real += orient * ((u.actual > v.actual) - (u.actual < v.actual));
                        pair.sham += orient * ((u.permuted > v.permuted) - (u.permuted < v.permuted));
                        pair.usual += orient * std::tanh(expected / .23f);
                        for (int arm = 0; arm < 2; ++arm) {
                            float delta = arm ? u.permuted - v.permuted : u.actual - v.actual;
                            float residual = delta - expected;
                            float precedence = ((delta > 0) - (delta < 0)) - std::tanh(expected / .23f);
                            add(votes[arm][left.candidate], residual, precedence, weight, shared >= 3, std::abs(delta));
                            add(votes[arm][right.candidate], -residual, -precedence, weight, shared >= 3, std::abs(delta));
                        }
                    }
                }
            }
            found.clear();
        }
        touched.clear();
        matches.clear();

        for (const auto& entry : compared)
            pairs.write(reinterpret_cast<const char*>(&entry.second), sizeof(Pair));
        for (int j = 0; j < size; ++j) {
            float row[10];
            row[0] = support[j];
            row[1] = triples[j];
            for (int arm = 0; arm < 2; ++arm) {
                for (int k = 0; k < 4; ++k) {
                    auto& vote = votes[arm][j];
                    row[2 + arm * 4 + k] = vote.sum[k] / (2.f + vote.weight[k]);
                }
            }
            out.write(reinterpret_cast<char*>(row), sizeof(row));
        }
    }
    out.close();
    pairs.close();
    if (!out || !pairs) return 3;
    if (std::rename((path + "vote.partial").c_str(), (path + "vote.bin").c_str())) return 4;
    if (std::rename((path + "pairs.partial").c_str(), (path + "pairs.bin").c_str())) return 4;
}
