#include <algorithm>
#include <cstdint>

extern "C" void aggregate(int n, int largest, const int* map, const int* hist, const int8_t* hcat,
                          const int8_t* comparison_category, const float* update, const int8_t* orientation,
                          int* degrees, float* real, float* flip) {
    constexpr int width=20, slots=32;
    for(int i=0;i<n;++i) {
        int seen[slots],used=0;
        for(int j=0;j<slots;++j) {
            const int at=i*slots+j, iid=hist[at];
            if(iid<=0 || iid>largest) continue;
            const int k=map[iid];
            if(k<0 || std::find(seen,seen+used,k)!=seen+used) continue;
            seen[used++]=k;
            const int parts=(hcat[at]==comparison_category[i])?2:1;
            for(int s=0;s<parts;++s) {
                const int64_t cell=(int64_t)k*2+s;
                ++degrees[cell];
                for(int d=0;d<width;++d) {
                    const float v=update[(int64_t)i*width+d];
                    real[cell*width+d]+=v;
                    flip[cell*width+d]+=orientation[i]*v;
                }
            }
        }
    }
}
