#include <cstdint>
#include <cstring>
#include <algorithm>

extern "C" void gather_rows(const int8_t* __restrict src, const int32_t* __restrict ids,
                            int64_t n, int8_t* __restrict dst, int ahead) {
    for (int64_t i=0;i<n;++i) {
        if (ahead>0 && i+ahead<n) {
            const auto* future=src+int64_t(ids[i+ahead])*128;
            __builtin_prefetch(future,0,0); __builtin_prefetch(future+64,0,0);
        }
        std::memcpy(dst+i*128,src+int64_t(ids[i])*128,128);
    }
}

#include <unistd.h>
#include <vector>
#include <cerrno>
extern "C" int read_rows(int fd,const int32_t* ids,int64_t n,int8_t* dst,int tile) {
    if (tile==1) {
        for (int64_t i=0;i<n;i++) if(pread(fd,dst+i*128,128,int64_t(ids[i])*128)!=128) return errno?errno:EIO;
        return 0;
    }
    std::vector<int8_t> buffer(size_t(tile)*128);
    for (int64_t i=0;i<n;) {
        const int64_t start=(int64_t(ids[i])/tile)*tile;
        const int64_t end=std::upper_bound(ids+i,ids+n,start+tile-1)-ids;
        const int64_t bytes=(int64_t(ids[end-1])-start+1)*128;
        if(pread(fd,buffer.data(),bytes,start*128)!=bytes) return errno?errno:EIO;
        for (;i<end;++i) std::memcpy(dst+i*128,buffer.data()+(int64_t(ids[i])-start)*128,128);
    }
    return 0;
}
