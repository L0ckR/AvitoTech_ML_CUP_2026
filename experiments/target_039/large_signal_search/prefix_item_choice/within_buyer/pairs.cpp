#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

struct Choice {
    int cut;
    std::array<int, 3> rival;
    uint64_t random;
};

extern "C" int build_pairs(int n, int start, const int32_t* history, const int8_t* cats,
        const int8_t* types, const int8_t* sources, const int16_t* codes, const int32_t* ids,
        const uint8_t* freq_cell, int32_t* tasks, int8_t* later_slots) {
    int count = 0;
    for (int row = 0; row < n; ++row) {
        const int owner = row + start;
        auto hist = history + 32*row;
        auto cat = cats + 32*row;
        auto type = types + 32*row;
        auto source = sources + 32*row;
        std::mt19937_64 gen(6712449507ULL + owner);
        int length = 0;
        while (length < 32 && hist[length] > 0) ++length;
        std::vector<Choice> possible;
        for (int cut = 1; cut <= std::min(15,length-5); ++cut) {
            const int a = hist[cut];
            if (ids[a] <= 0 || codes[a] <= 0 || cat[cut] <= 0 || type[cut] < 0 || source[cut] < 0) continue;
            auto seen_older = [&](int token) {
                return std::any_of(hist+cut+1,hist+length,[&](int old) {return ids[old] == ids[token];});
            };
            if (seen_older(a)) continue;
            std::vector<int> rivals;
            for (int j = cut-1; j >= std::max(0,cut-12); --j) {
                const int b = hist[j];
                if (ids[b] <= 0 || ids[b] == ids[a] || codes[b] <= 0 || cat[j] <= 0 ||
                    type[j] != type[cut] || source[j] != source[cut] || freq_cell[b] != freq_cell[a] || seen_older(b)) continue;
                // Only the first appearance of B after A qualifies; compare actual decisions.
                if (std::any_of(hist+j+1,hist+cut,[&](int t){ return ids[t] == ids[b]; })) continue;
                rivals.push_back(j);
            }
            if (rivals.empty()) continue;
            std::shuffle(rivals.begin(),rivals.end(),gen);
            Choice ch{cut, {-1,-1,-1},gen()};
            for (int j: rivals) {
                const int b = hist[j];
                if (cat[j] == cat[cut] && codes[b] == codes[a] && ch.rival[0] == -1) ch.rival[0] = j;
                if (cat[j] == cat[cut] && codes[b] != codes[a] &&
                    (codes[b]-1)/64 == (codes[a]-1)/64 && ch.rival[1] == -1) ch.rival[1] = j;
            }
            for (int j: rivals) if (j != ch.rival[0] && j != ch.rival[1]) {
                ch.rival[2] = j;
                break;
            }
            possible.push_back(ch);
        }
        std::sort(possible.begin(),possible.end(),[](const Choice& a,const Choice& b) {
            for (int j=0;j<2;++j) if ((a.rival[j]>=0) != (b.rival[j]>=0)) return a.rival[j]>=0;
            return a.random < b.random;
        });
        std::vector<int> used;
        for (const auto& ch: possible) {
            const int a = hist[ch.cut];
            if (std::find(used.begin(),used.end(),ids[a]) != used.end()) continue;
            used.push_back(ids[a]);
            int32_t* target = tasks+6*count;
            target[0] = owner; target[1] = ch.cut; target[2] = a;
            for (int j=0;j<3;++j) {
                int pos = ch.rival[j];
                target[3+j] = pos<0 ? 0 : hist[pos];
                later_slots[3*count+j] = pos;
            }
            ++count;
            if (used.size() == 4) break;
        }
    }
    return count;
}
