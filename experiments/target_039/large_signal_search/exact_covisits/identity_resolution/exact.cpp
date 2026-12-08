#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" uint64_t XXH64(const void*, size_t, uint64_t);

// The truncated hash only finds candidate matches. All output edges are checked byte by byte.
int main(int argc, char** argv) {
    if (argc != 4) return 1;
    int fd=open(argv[1], O_RDONLY);
    struct stat info{};
    if (fd<0 || fstat(fd,&info) || info.st_size%128) return 2;
    const size_t n=info.st_size/128;
    if(n >= (size_t(1)<<27)) return 3;
    const auto* bytes=static_cast<const uint8_t*>(mmap(nullptr,info.st_size,PROT_READ,MAP_PRIVATE,fd,0));
    if (bytes==MAP_FAILED) return 4;
    std::vector<uint64_t> keys;
    keys.reserve(n);
    std::array<uint8_t,128> zeros{};
    size_t zero_rows=0;
    for(size_t i=0;i<n;++i) {
        const auto* row=bytes+128*i;
        if(std::memcmp(row,zeros.data(),128)==0) { ++zero_rows; continue; }
        keys.push_back((XXH64(row,128,0)<<27)|i);
    }
    std::sort(keys.begin(),keys.end());
    std::ofstream pairs(argv[2],std::ios::binary);
    size_t n_edges=0, groups=0, hash_false=0,largest=1;
    constexpr uint64_t mask=(uint64_t(1)<<27)-1;
    for(size_t l=0;l<keys.size();) {
        size_t r=l+1;
        while(r<keys.size() && ((keys[l]^keys[r])>>27)==0) ++r;
        if(r-l>1) {
            std::vector<std::pair<int32_t,size_t>> reps;
            for(size_t j=l;j<r;++j) {
                int32_t idx=keys[j]&mask;
                auto match=std::find_if(reps.begin(),reps.end(),[&](auto entry){
                    return std::memcmp(bytes+size_t(idx)*128,bytes+size_t(entry.first)*128,128)==0;
                });
                if(match==reps.end()) { reps.emplace_back(idx,1); continue; }
                std::array<int32_t,2> edge{idx,match->first};
                pairs.write(reinterpret_cast<const char*>(edge.data()),sizeof(edge));
                ++n_edges;
                if(++match->second==2) ++groups;
                largest=std::max(largest,match->second);
            }
            hash_false += reps.size()-1;
        }
        l=r;
    }
    if(!pairs) return 5;
    std::ofstream out(argv[3]);
    out << "{\"rows\":"<<n<<",\"zero_rows\":"<<zero_rows<<",\"distinct_nonzero_vectors\":"<<n-zero_rows-n_edges
        <<",\"repeated_nonzero_classes\":"<<groups<<",\"repeated_nonzero_rows_beyond_first\":"<<n_edges
        <<",\"largest_identical_class\":"<<largest<<",\"nonidentical_classes_in_same_hash_bucket\":"<<hash_false<<"}\n";
    munmap(const_cast<uint8_t*>(bytes),info.st_size);
    close(fd);
}
