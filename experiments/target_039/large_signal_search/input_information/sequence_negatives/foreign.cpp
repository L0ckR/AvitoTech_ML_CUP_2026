#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct State {int exposed=0,chosen=0,eligible=0;uint64_t best=UINT64_MAX;int payload[12]{};};
static uint64_t hash64(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
extern "C" void earlier(const uintptr_t* tables,const int* counts,int parts,int cut,const int* queries,int nr,const int* blocked,int nb,int* dest){
    std::unordered_map<int,State> bank;for(int j=0;j<nr;++j)bank.try_emplace(queries[j]);
    std::unordered_set<int> avoid(blocked,blocked+nb);
    for(int p=0;p<parts;++p){
        const uintptr_t* b=tables+p*10;
        const auto* f=(const int*)b[0];const auto* u=(const int*)b[1];const auto* t=(const int*)b[2];const auto* o=(const int*)b[3];
        const auto* it=(const int*)b[4];const auto* ix=(const int*)b[5];const auto* c=(const int8_t*)b[6];
        const auto* pos=(const int16_t*)b[7];const auto* y=(const int8_t*)b[8];
        for(int d=0;d<counts[p];++d){
            if(t[d]>=cut || u[d]<=0 || avoid.count(u[d]))continue;
            int lo=o[d],hi=o[d+1];
            for(int j=lo;j<hi;++j){
                auto found=bank.find(it[j]);if(found==bank.end())continue;
                State &state=found->second;state.exposed++;if(y[j]!=1 || ix[j]<0)continue;
                if(std::count(it+lo,it+hi,it[j])!=1)continue;
                ++state.chosen;
                std::vector<int> opts;
                for(int k=lo;k<hi;++k)if(y[k]==0 && ix[k]>=0 && c[k]==c[j] && abs(pos[k]-pos[j])<=10 &&
                  std::count(it+lo,it+hi,it[k])==1)opts.push_back(k);
                if(opts.size()<3)continue;
                ++state.eligible;uint64_t priority=hash64((uint64_t(f[d])<<32)^uint32_t(it[j]));
                if(priority>=state.best)continue;state.best=priority;
                std::sort(opts.begin(),opts.end(),[&](int i,int k){return
                    abs(pos[i]-pos[j])==abs(pos[k]-pos[j])?it[i]<it[k]:abs(pos[i]-pos[j])<abs(pos[k]-pos[j]);});
                int tmp[12]={u[d],t[d],f[d],c[j],ix[j],pos[j],ix[opts[0]],ix[opts[1]],ix[opts[2]],pos[opts[0]],pos[opts[1]],pos[opts[2]]};
                std::copy(tmp,tmp+12,state.payload);
            }
        }
    }
    for(int j=0;j<nr;++j){const auto &s=bank.at(queries[j]);int* line=dest+15*j;
      line[0]=s.exposed;line[1]=s.chosen;line[2]=s.eligible;std::copy(s.payload,s.payload+12,line+3);}
}
