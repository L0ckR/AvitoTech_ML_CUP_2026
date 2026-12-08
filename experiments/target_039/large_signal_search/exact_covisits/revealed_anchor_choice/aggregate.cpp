#include <cstdint>
#include <algorithm>

// One vote per historical anchor per donor. The same buyer never supplies two rows.
extern "C" void collect(int n, int w, int width, int maxid, const int* lookup,
                        const int* history, const int8_t* categories, const int* indices,
                        const float* delta, const int8_t* signs, int* degree, int8_t* cat,
                        int* embedding, float* real, float* flip) {
    for (int j=0;j<n;++j) {
        int last[64]; int used=0;
        for (int k=0;k<w;++k) {
            const int idx=j*128+k, raw=history[idx];
            if (raw<=0 || raw>maxid) continue;
            const int id=lookup[raw]; if(id<0) continue;
            if(std::find(last,last+used,id)!=last+used) continue;
            last[used++]=id;
            ++degree[id];cat[id]=categories[idx];if(indices[idx]>=0)embedding[id]=indices[idx];
            float* r=&real[(int64_t)id*width];float* f=&flip[(int64_t)id*width];
            const float* d=&delta[(int64_t)j*width];const float sign=signs[j];
            for(int x=0;x<width;++x){ r[x]+=d[x]; f[x]+=sign*d[x]; }
        }
    }
}
