#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
uint32_t mix(uint32_t x){x ^= x>>16; x*=0x7feb352d; x^=x>>15; x*=0x846ca68b; return x^(x>>16);}
struct Seen {int view=-1; int strong=-1;};
}
extern "C" int extract(int n,const int* offset,const int* id,const int* ix,const int* cat,const int* kind,
                       const int* src,const int* key,int* result) {
    for(int feed=0;feed<n;++feed){
        int begin=offset[feed],end=offset[feed+1]; int* out=result+feed*19;
        std::fill(out,out+19,-1);
        std::unordered_map<int,Seen> seen;
        for(int j=begin;j<end;++j) if(id[j]>0) {
            auto &state=seen[id[j]];
            if(kind[j]==1) state.view=j;
        }
        for(int j=begin;j<end;++j) if(id[j]>0&&kind[j]>=2&&kind[j]<=9&&src[j]==1) {
            auto &state=seen[id[j]];
            // Last chronological index encountered here is the first such event AFTER this first view.
            if(j<state.view) state.strong=j;
        }
        int best_gap=99; uint32_t best_hash=~uint32_t(0);
        std::array<int,19> best;
        for(auto &p:seen){
            int a=p.second.view,high=p.second.strong;
            if(a<begin+24||high<begin||ix[a]<0||cat[a]<0||src[a]<=0)continue;
            for(int b=std::max(begin+24,a-8);b<std::min(end,a+9);++b){
                if(b==a||id[b]<=0||id[a]==id[b]||ix[b]<0||ix[b]==ix[a]||cat[a]!=cat[b]||src[a]!=src[b]||kind[b]!=1)continue;
                auto neg=seen.find(id[b]); if(neg==seen.end()||neg->second.view!=b||neg->second.strong>=0)continue;
                int cutoff=std::min(a,b),gap=std::abs(a-b);
                if(high>=cutoff||cutoff-high>24||gap>best_gap)continue;
                uint32_t hash=mix(uint32_t(key[feed])^mix(id[a])^mix(id[b]));
                if(gap==best_gap&&hash>=best_hash)continue;
                std::array<int,19> trial;trial.fill(-1);trial[0]=a-begin;trial[1]=b-begin;trial[2]=high-begin;
                int h=0;
                for(int j=std::max(a,b)+1;j<end&&h<16;++j){
                    if(id[j]<=0||ix[j]<0||id[j]==id[a]||id[j]==id[b]||ix[j]==ix[a]||ix[j]==ix[b])continue;
                    bool visited=false;
                    for(int x=0;x<h;++x){int k=begin+trial[3+x];visited|=(id[j]==id[k]||ix[j]==ix[k]);}
                    if(!visited)trial[3+h++]=j-begin;
                }
                if(h<3)continue;
                best=trial;best_gap=gap;best_hash=hash;
            }
        }
        if(best_gap<99)std::copy(best.begin(),best.end(),out);
    }
    return 0;
}
