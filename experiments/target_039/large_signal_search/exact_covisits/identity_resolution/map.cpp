#include <cstdint>
#include <cstddef>

// Zero is an unused slot. A negative map value records several known values at the key.
static inline void associate(int32_t &slot,int32_t value) {
    if (slot==0) slot=value;
    else if (slot!=value) slot=-1;
}
extern "C" int update(const int32_t* ids,const int32_t* idx,size_t n,
                     int32_t* names,int32_t* rows,uint8_t* hidden,size_t num_vectors,size_t max_ids,int64_t* cnt) {
    for(size_t k=0;k<n;++k) {
        const int32_t i=ids[k],j=idx[k];
        if(j>=int64_t(num_vectors) || i>=int64_t(max_ids)) return 1;
        cnt[0]++;
        if(i<=0) {
            cnt[1]++;
            if(i==0) cnt[2]++;
            if(j>=0) {hidden[j]=1;cnt[3]++;}
        } else if(j>=0) {
            associate(names[j],i);associate(rows[i],j+1);cnt[4]++;
        } else cnt[5]++;
    }
    return 0;
}
