#include <cstdint>
#include <algorithm>

extern "C" int count_targets(int rows, const int32_t *meta, const int32_t *items,
    const uint8_t *type, const int32_t *loc, const int8_t *origin,
    uint32_t *counts, int universe, int64_t *stats) {
    for (int b=0;b<rows;++b) {
        int row=loc[b];
        if (row<0) continue;
        int offset=meta[5*b+3],len=meta[5*b+4];
        if(len<0 || len>256) return 1;
        ++stats[0]; stats[1]+=len;
        int32_t seen[512]{};
        int prev=1<<20;
        for(int p=len-1;p>=0;--p) {
            int id=items[offset+p];
            if(id<=0) continue;
            if(id>=universe) return 2;
            uint32_t h=(uint32_t(id)*2654435761U)>>23;
            while(seen[h] && seen[h]!=id) h=(h+1)&511;
            bool fresh=!seen[h]; seen[h]=id;
            if(p>=128) continue;
            if(fresh && type[offset+p]==1 && origin[row*128+p]==1) {
                ++stats[2];
                if(prev-p<=16) { ++counts[id]; ++stats[3]; }
            }
            prev=p;
        }
    }
    return 0;
}
