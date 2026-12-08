#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
struct Donor {
    int owner, time, feed, offset, length;
};
struct Sequences {
    std::unordered_map<int, size_t> keys;
    std::vector<std::vector<uint32_t>> occurrences;
    std::vector<Donor> donors;
    std::vector<int> items;
    const int *mapped_items = nullptr;
    std::array<double, 256> recency;
    Sequences(const int *ids, int n) : occurrences(n) {
        keys.reserve(n);
        for (int j = 0; j < n; ++j) keys.emplace(ids[j], j);
        for (int j = 0; j < 256; ++j) recency[j] = std::pow(0.95, j);
    }
};
}
extern "C" {
void *new_index(const int *keys, int n) { return new Sequences(keys, n); }
void free_index(void *handle) { delete static_cast<Sequences*>(handle); }

void append(void *handle, const int *selected, int n, const int *owner, const int *time, const int *feed,
            const int *offset, const int *history) {
    auto &idx = *static_cast<Sequences*>(handle);
    for (int j = 0; j < n; ++j) {
        int f = selected[j], first = offset[f], length = offset[f+1] - first;
        uint32_t seq = static_cast<uint32_t>(idx.donors.size());
        idx.donors.push_back({owner[f],time[f],feed[f],static_cast<int>(idx.items.size()),length});
        idx.items.insert(idx.items.end(), history+first, history+first+length);
        for (int p = 0; p < length; ++p) {
            auto found = idx.keys.find(history[first+p]);
            if (found != idx.keys.end()) idx.occurrences[found->second].push_back((seq << 8) | p);
        }
    }
}

// The full-data variant borrows a read-only, file-backed item array throughout its query lifetime.
// Metadata is copied into the same representation as the small-data variant; postings and scoring are shared.
void attach_sources(void *handle, int n, const int *metadata, const int *mapped_items) {
    auto &idx=*static_cast<Sequences*>(handle);
    idx.mapped_items=mapped_items;
    idx.donors.reserve(n);
    int largest=0;
    for (const auto &key : idx.keys) largest=std::max(largest,key.first);
    std::vector<uint64_t> queried(static_cast<size_t>(largest)/64+1, 0);
    for (const auto &key : idx.keys) queried[key.first/64] |= uint64_t(1) << (key.first%64);
    for (int seq=0;seq<n;++seq) {
        const int *row=metadata+5ull*seq;
        idx.donors.push_back({row[0],row[1],row[2],row[3],row[4]});
        for (int p=0;p<row[4];++p) {
            int item=mapped_items[row[3]+p];
            if (item<=0 || item>largest || !(queried[item/64] & (uint64_t(1) << (item%64)))) continue;
            idx.occurrences[idx.keys.at(item)].push_back((static_cast<uint32_t>(seq)<<8)|p);
        }
    }
}

void finalize(void *handle) {
    auto &idx = *static_cast<Sequences*>(handle);
    for (auto &records : idx.occurrences) {
        if (records.size() <= 3000) continue;
        std::sort(records.begin(),records.end(),[&](uint32_t left, uint32_t right){
            const auto &a=idx.donors[left>>8], &b=idx.donors[right>>8];
            if(a.time!=b.time) return a.time>b.time;
            if(a.feed!=b.feed) return a.feed>b.feed;
            return (left & 255u)<(right & 255u);
        });
    }
}

// The fourth field records coverage by recent anchors. Only the first three train the readout.
void query(void *handle, int feeds, const int *owner, const int *time, const int *coff,
           const int *candidate, const int *hoff, const int *history, float *out, int64_t *audit) {
    auto &idx = *static_cast<Sequences*>(handle);
    const int *donor_items = idx.mapped_items ? idx.mapped_items : idx.items.data();
    for (int f = 0; f < feeds; ++f) {
        int n = hoff[f+1]-hoff[f];
        std::unordered_map<int,int> nearest;
        nearest.reserve(n);
        for (int p=0;p<n;++p) {
            const int item=history[hoff[f]+p];
            if (item>0) nearest.emplace(item,p);
        }
        if(nearest.empty()) continue;
        for (int r=coff[f];r<coff[f+1];++r) {
            int c=candidate[r];
            auto key=idx.keys.find(c);
            if(key==idx.keys.end()) continue;
            const auto &occ=idx.occurrences[key->second];
            int scanned=0;
            double similarity=0;
            bool recent_near=false;
            for (auto encoded : occ) {
                const auto &src=idx.donors[encoded>>8];
                if(src.owner==owner[f]) {++audit[0];continue;}
                if(src.time>=time[f]) {++audit[1];continue;}
                if(scanned==3000) {++audit[2];break;}
                ++scanned;
                int p=static_cast<int>(encoded & 255u);
                for (int h=std::max(0,p-20);h<std::min(src.length,p+21);++h) {
                    int anchor=donor_items[src.offset+h];
                    if(anchor==c) continue;
                    auto age=nearest.find(anchor);
                    if(age!=nearest.end()) {
                        similarity+=idx.recency[age->second]/std::abs(h-p);
                        recent_near |= age->second < 32;
                    }
                }
            }
            float *v=out+4*r;
            v[0]=similarity;v[1]=scanned;v[2]=similarity/std::sqrt(scanned+1.);
            v[3]=recent_near;
        }
    }
}
}
