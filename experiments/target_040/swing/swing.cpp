#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t users = 1u << 22;
constexpr uint32_t mask = users - 1;
constexpr int keep = 32;

uint64_t hash64(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}

int overlap(const uint32_t* offsets, const uint32_t* items, uint32_t u, uint32_t v) {
    auto a = items + offsets[u], z = items + offsets[u+1];
    auto b = items + offsets[v], end = items + offsets[v+1];
    int common = 0;
    while (a != z && b != end) {
        if (*a < *b) ++a;
        else if (*b < *a) ++b;
        else { ++a; ++b; ++common; }
    }
    return common;
}
}

extern "C" void reverse_index(const uint32_t* ptr, const uint32_t* posts, int max_item,
                              uint32_t* buyer_ptr, uint32_t* buyer_items) {
    std::fill(buyer_ptr, buyer_ptr + users + 1, 0);
    for (uint32_t j=0; j<ptr[max_item+1]; ++j) ++buyer_ptr[(posts[j] & mask)+1];
    for (uint32_t u=0; u<users; ++u) buyer_ptr[u+1] += buyer_ptr[u];
    std::vector<uint32_t> cursor(buyer_ptr, buyer_ptr+users);
    for (int item=0; item<=max_item; ++item) {
        for (auto j=ptr[item]; j<ptr[item+1]; ++j) {
            buyer_items[cursor[posts[j] & mask]++] = static_cast<uint32_t>(item);
        }
    }
}

// Each invocation sees complete official scoring feeds, strictly after the entire donor period.
extern "C" void lookup_swing(const uint32_t* ptr, const uint32_t* posts, int max_item,
        const uint32_t* buyer_ptr, const uint32_t* buyer_items, int nfeed, const int32_t* offsets,
        const int32_t* candidates, const int32_t* histories, float* out, uint64_t* counts) {
    std::vector<uint64_t> marked(users, 0);
    std::vector<uint32_t> touched;
    std::array<std::vector<uint32_t>,64> common;
    for (int f=0; f<nfeed; ++f) {
        const auto anchors = histories+size_t(f)*64;
        touched.clear();
        for (int k=0; k<64; ++k) {
            const int a = anchors[k];
            if (a<=0 || a>max_item || std::find(anchors,anchors+k,a)!=anchors+k) continue;
            for (auto j=ptr[a]; j<ptr[a+1]; ++j) {
                const auto u = posts[j] & mask;
                if (!marked[u]) touched.push_back(u);
                marked[u] |= uint64_t(1) << k;
            }
        }
        for (int row=offsets[f]; row<offsets[f+1]; ++row) {
            const int item = candidates[row];
            if (item<=0 || item>max_item) continue;
            uint64_t used = 0;
            for (auto j=ptr[item]; j<ptr[item+1]; ++j) {
                const auto u = posts[j] & mask;
                auto bits = marked[u];
                while (bits) {
                    const int k = __builtin_ctzll(bits);
                    bits &= bits-1;
                    if (item == anchors[k]) continue;
                    used |= uint64_t(1)<<k;
                    common[k].push_back(u);
                }
            }
            double singles=0, max_single=0, pairs=0, max_pair=0, sum=0, peak=0;
            int supported=0;
            while (used) {
                const int k = __builtin_ctzll(used);
                used &= used-1;
                auto& list = common[k];
                const int n = int(list.size());
                ++supported;
                singles += n;
                max_single = std::max(max_single, double(n));
                const double total_pairs = double(n)*(n-1)/2;
                pairs += total_pairs;
                max_pair = std::max(max_pair,total_pairs);
                if (n>=2) {
                    ++counts[0];
                    if (n>keep) {
                        ++counts[1];
                        const auto salt = hash64((uint64_t(uint32_t(anchors[k]))<<32) | uint32_t(item));
                        std::nth_element(list.begin(),list.begin()+keep,list.end(),[salt](uint32_t a,uint32_t b){
                            return hash64(salt^a)<hash64(salt^b);
                        });
                    }
                    double score=0;
                    const int limit=std::min(n,keep);
                    for (int i=0;i<limit;++i) for (int j=0;j<i;++j) {
                        score += 1.0/(1.0+overlap(buyer_ptr,buyer_items,list[i],list[j]));
                    }
                    score *= total_pairs / (double(limit)*(limit-1)/2);
                    sum += score;
                    peak = std::max(peak,score);
                }
                list.clear();
            }
            float* output=out+size_t(row)*8;
            const double values[]={std::log1p(singles),std::log1p(max_single),std::log1p(pairs),
                std::log1p(max_pair),std::log1p(supported),std::log1p(sum),std::log1p(peak),
                pairs > 0 ? sum/pairs : 0.0};
            std::copy(values,values+8,output);
        }
        for (auto u:touched) marked[u]=0;
    }
}
