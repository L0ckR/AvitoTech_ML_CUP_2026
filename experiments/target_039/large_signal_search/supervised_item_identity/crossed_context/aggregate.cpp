#include <cstdint>
extern "C" void add_rows(int n, const int32_t* row,const float* x, double* totals,int32_t* counts){
    constexpr int width=40;
    for(int i=0;i<n;++i){
        ++counts[row[i]];
        auto* dst=totals+int64_t(row[i])*width;
        auto* src=x+int64_t(i)*width;
        for(int j=0;j<width;++j)dst[j]+=src[j];
    }
}
