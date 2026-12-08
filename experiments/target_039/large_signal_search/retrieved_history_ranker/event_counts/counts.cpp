#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" void count_events(int term_count, const int *terms, int64_t events, const int *items,
                             const uint8_t *types, uint32_t *counts) {
    const int last=terms[term_count-1];
    std::vector<int> row(static_cast<size_t>(last)+1,-1);
    for (int k=0; k<term_count; ++k) row[terms[k]]=k;
    for (int64_t k=0; k<events; ++k) {
        int item=items[k];
        if (item<=0 || item>last) continue;
        int selected=row[item];
        if (selected>=0) ++counts[static_cast<size_t>(selected)*10+types[k]-1];
    }
}

extern "C" int subtract_owner(int nf, const int *owner, const int *cutoff, const int *srcrow,
                              const int *source_meta,const int *source_items,const uint8_t *source_types,
                              const int *off,const int *candidate,const int *term_row,
                              const uint32_t *global,float *out,int64_t *subtracted) {
    for (int f=0; f<nf; ++f) {
        std::unordered_map<int,std::array<uint32_t,10>> own;
        int seq=srcrow[f];
        if (seq>=0) {
            const int *meta=source_meta+5ull*seq;
            if (owner[f]<=0 || meta[0]!=owner[f] || meta[1]>=cutoff[f]) return 1;
            own.reserve(meta[4]);
            for (int p=meta[3];p<meta[3]+meta[4];++p) {
                ++own[source_items[p]][source_types[p]-1];
            }
        }
        for (int r=off[f]; r<off[f+1]; ++r) {
            const uint32_t *all=global+10ull*term_row[r];
            auto found=own.find(candidate[r]);
            for (int t=0;t<10;++t) {
                const uint32_t my=found==own.end() ? 0 : found->second[t];
                if (my>all[t] || all[t]-my>16777216u) return 2;
                out[10ull*r+t]=static_cast<float>(all[t]-my);
                subtracted[t]+=my;
            }
        }
    }
    return 0;
}
