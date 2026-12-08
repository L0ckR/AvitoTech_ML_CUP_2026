#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>

namespace fs=std::filesystem;
template<class T> struct Data {
    const T *p;size_t n;
    explicit Data(const fs::path &path){
        int fd=open(path.c_str(),O_RDONLY);
        if(fd<0)throw std::runtime_error(path.string());
        size_t bytes=fs::file_size(path);if(bytes%sizeof(T))throw std::runtime_error(path.string());
        p=(const T*)mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);close(fd);n=bytes/sizeof(T);
        if(p==MAP_FAILED)throw std::runtime_error(path.string());
    }
    const T& operator[](size_t k)const{return p[k];}
    ~Data(){munmap((void*)p,n*sizeof(T));}
};
struct Item {int id,ix,cat;};
struct Doc {int offset,n,uid;};
struct Match {int order,inv,cat1,cat2;};
struct Meta {int uid,c,h;};
struct Acc {int doc,count;float weight;};
struct Vec {int8_t x[128];};
inline int dot(const Vec& a,const Vec& b) {
    __m256i v=_mm256_setzero_si256();
    for(int i=0;i<128;i+=16){
        auto x=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a.x+i)));
        auto y=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b.x+i)));
        v=_mm256_add_epi32(v,_mm256_madd_epi16(x,y));
    }
    auto x=_mm_add_epi32(_mm256_extracti128_si256(v,1),_mm256_castsi256_si128(v));
    x=_mm_hadd_epi32(x,x);x=_mm_hadd_epi32(x,x);return _mm_cvtsi128_si32(x);
}
