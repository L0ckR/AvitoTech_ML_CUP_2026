#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

struct Anchor {
    int pos;
    std::array<int,16> history;
    int size;
};

static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

extern "C" void select_pairs(int n, const int* offsets, const int* items, const int* idx,
    const int8_t* cat, const int8_t* type, const int8_t* src, const int8_t* vectors,
    int* targets, int* contexts, float* cosine) {
    for (int row=0; row<n; ++row) {
        const int first=offsets[row], end=offsets[row+1];
        std::unordered_map<int,int> counts;
        counts.reserve(end-first);
        for (int j=first; j<end; ++j) ++counts[items[j]];
        std::vector<Anchor> anchors;
        for (int block=first; block<end; block+=12) {
            uint32_t best=std::numeric_limits<uint32_t>::max();
            int select=-1;
            for (int j=block; j<std::min(block+12,end); ++j) {
                if (items[j]<=0 || idx[j]<0 || cat[j]<=0 || type[j]!=1 || src[j]!=1 || counts[items[j]]!=1) continue;
                const uint32_t priority=mix(static_cast<uint32_t>(items[j]));
                if (select<0 || priority<best) { select=j; best=priority; }
            }
            if (select<0) continue;
            Anchor a{select, {}, 0};
            a.history.fill(-1);
            for (int j=select+1; j<end && a.size<16; ++j) {
                if (items[j]<=0) continue;
                bool seen=false;
                for (int k=0; k<a.size; ++k) seen |= (items[j]==items[a.history[k]]);
                if (!seen) a.history[a.size++]=j;
            }
            if (a.size>=8) anchors.push_back(a);
        }
        double best=-1.;
        for (size_t i=0; i<anchors.size(); ++i) for (size_t j=i+1; j<anchors.size(); ++j) {
            const auto &a=anchors[i], &b=anchors[j];
            int x=a.pos,y=b.pos;
            if (a.history[a.size-1]>=y || cat[x]!=cat[y] || idx[x]==idx[y]) continue;
            bool leak=false;
            for (const auto* t:{&a,&b}) for (int k=0; k<t->size; ++k) {
                const int v=idx[t->history[k]];
                leak |= (v==idx[x] || v==idx[y]);
            }
            if (leak) continue;
            const int8_t *vx=vectors+int64_t(idx[x])*128,*vy=vectors+int64_t(idx[y])*128;
            int xy=0,xx=0,yy=0;
            for (int k=0;k<128;++k) { xy+=int(vx[k])*vy[k]; xx+=int(vx[k])*vx[k]; yy+=int(vy[k])*vy[k]; }
            const double sim=xy/std::sqrt(std::max(double(xx)*yy,1.));
            if (sim<.25 || sim>.965 || sim<=best) continue;
            best=sim;
            for (int side=0;side<2;++side) {
                const auto& t=side?b:a;
                targets[2*row+side]=t.pos;
                std::copy(t.history.begin(),t.history.end(),contexts+(row*2+side)*16);
            }
            cosine[row]=static_cast<float>(best);
        }
    }
}
