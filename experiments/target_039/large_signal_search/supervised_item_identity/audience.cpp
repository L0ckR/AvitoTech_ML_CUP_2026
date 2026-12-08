// Accumulate only pre-impression user vectors and IDs of actually displayed listings.
#include <cstdint>

extern "C" int64_t accumulate(int32_t feeds, const int32_t* offsets, const int32_t* items,
                              const uint8_t* allowed, const int32_t* lookup, int32_t lookup_size,
                              const float* user, float* sums, int32_t* count) {
    constexpr int width=64;
    int64_t observations=0;
    for (int i=0; i<feeds; ++i) {
        if (!allowed[i]) continue;
        const auto* profile=user+int64_t(i)*width;
        for (int j=offsets[i]; j<offsets[i+1]; ++j) {
            const int id=items[j];
            if (id<0 || id>=lookup_size) continue;
            const int row=lookup[id];
            if (row<0) continue;
            ++count[row];
            ++observations;
            auto* dst=sums+int64_t(row)*width;
            for(int k=0; k<width; ++k) dst[k]+=profile[k];
        }
    }
    return observations;
}
