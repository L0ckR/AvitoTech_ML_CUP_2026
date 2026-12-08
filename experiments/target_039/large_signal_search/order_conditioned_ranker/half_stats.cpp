#include "../order_mixture/sequence.cpp"
#include <array>
#include <limits>
static uint32_t hash32(uint32_t x){
    x^=x>>16; x*=0x7feb352d; x^=x>>15; x*=0x846ca68b; return x^(x>>16);
}
// The seven input channels of encode are local to one half: the first is empty.
extern "C" void clean_stats(int nf,const int64_t* offsets,const int32_t* feeds,const int32_t* items,
               const float* raw,const int32_t* cats,float* result,uint8_t* half){
    for(int f=0;f<nf;f++){
        const int start=offsets[f],end=offsets[f+1];
        std::array<std::vector<int>,2> seen;
        std::mt19937 gen(hash32(uint32_t(feeds[f])^0xb766ee32u));
        for(int k=start;k<end;k++){
            int side=hash32(uint32_t(items[k])^hash32(uint32_t(feeds[f])^0x6537ddd3u))&1;
            seen[side].push_back(k);half[k]=side;
        }
        for(int side=0;side<2;side++){
            auto &v=seen[side];
            if(v.size()>=8)v.resize(v.size()-2);
            int n=v.size();
            if(n<2)continue;
            std::vector<float> z(n*7,0);
            std::vector<int> cat(n),code(n,-1),rank(n),o(n);
            std::iota(o.begin(),o.end(),0);
            for(int k=0;k<n;k++){cat[k]=cats[v[k]];z[k*7+6]=raw[v[k]*6+5];}
            for(int feat=0;feat<5;feat++){
                rank.clear();
                for(int j=0;j<n;j++)if(std::isfinite(raw[v[j]*6+feat]))rank.push_back(j);
                auto val=[&](int j){return raw[v[j]*6+feat];};
                std::sort(rank.begin(),rank.end(),[&](int a,int b){return val(a)<val(b);});
                for(size_t lo=0;lo<rank.size();){
                    size_t hi=lo+1;
                    while(hi<rank.size() && val(rank[hi])==val(rank[lo]))hi++;
                    float percentile=(lo+hi+1)*.5f;
                    for(size_t t=lo;t<hi;t++)z[rank[t]*7+1+feat]=percentile;
                    lo=hi;
                }
            }
            for(int fake=0;fake<2;fake++){
                if(fake)std::shuffle(o.begin(),o.end(),gen);
                float stats[width]{};
                encode(o,z.data(),cat.data(),code.data(),stats);
                auto out=result+((f*2+side)*2+fake)*32;
                std::copy(stats+5,stats+37,out);
            }
        }
    }
}
