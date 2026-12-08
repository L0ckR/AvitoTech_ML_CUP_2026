#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace {
constexpr int ncodes = 64, width = 128;
constexpr int weights[4] = {8,4,2,1};

struct Context {
    int ids[4]{}, codes[4]{}, positions[4]{}, size=0;
    void add(int item,int code,int position) {
        int k=0;
        while(k<size && ids[k]!=item) ++k;
        if (k==size && size<4) ++size;
        for(int j=std::min(k,3);j>0;--j) {
            ids[j]=ids[j-1]; codes[j]=codes[j-1]; positions[j]=positions[j-1];
        }
        ids[0]=item; codes[0]=code; positions[0]=position;
    }
};
}

extern "C" int accumulate(
    int n, const int32_t* meta, const int32_t* source_items, const uint8_t* source_types,
    const int32_t* local_rows, const int32_t* hidx, const int8_t* hcat, const int8_t* hsrc,
    const int16_t* books, int book_rows, const int32_t* mapping, int map_size,
    int32_t* profile, int32_t* support, int64_t* groups, int64_t* totals, int ncat, int64_t* stats) {
    for (int b=0;b<n;++b) {
        int row=local_rows[b];
        if(row<0) continue;
        const int len=meta[5*b+4], start=meta[5*b+3];
        if(len<0 || len>256) return 1;
        ++stats[0]; stats[1]+=len;
        int32_t seen[512]{};
        Context context;
        for(int p=len-1;p>=0;--p) {
            const int id=source_items[start+p];
            if(id<=0) continue;
            uint32_t h=(uint32_t(id)*2654435761U)>>23;
            while(seen[h] && seen[h]!=id) h=(h+1)&511U;
            bool fresh=!seen[h];
            seen[h]=id;
            if(p>=width) continue;
            int address=row*width+p;
            int ix=hidx[address], cat=hcat[address];
            if(ix>=book_rows || cat<0 || cat>=ncat) return 2;
            int code=ix<0 ? 64 : books[ix]/64;
            if(code<0 || code>64) return 3;
            if(hsrc[address]==1 && source_types[start+p]==1) {
                ++stats[2];
                if(fresh) {
                    ++stats[3];
                    int group=(cat*65+code)*ncodes;
                    int q=id<map_size ? mapping[id] : -1;
                    bool updated=false;
                    for(int j=0;j<context.size && context.positions[j]-p<=16;++j) {
                        int c=context.codes[j];
                        groups[group+c]+=weights[j]; totals[c]+=weights[j];
                        if(q>=0) profile[size_t(q)*ncodes+c]+=weights[j];
                        updated=true;
                    }
                    if(updated) {
                        ++stats[4];
                        if(q>=0) { ++support[q]; ++stats[5]; }
                    }
                }
            }
            if(ix>=0) context.add(id,code,p);
        }
    }
    return 0;
}
