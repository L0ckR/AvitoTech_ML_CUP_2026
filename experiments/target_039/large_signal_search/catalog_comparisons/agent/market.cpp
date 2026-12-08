#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>
#include <array>
#include <vector>

// One positive/close skip/matched distant skip per buyer and side of the focal
// positive. Absolute published position gaps are matched within three positions.
extern "C" void market(int nf,const int* off,const int* buyer,const int* item,
 const int* idx,const int8_t* cat,const uint8_t* target,const int* pos,
 const int8_t* vec,int* output){
 #pragma omp parallel for schedule(dynamic,16)
 for(int f=0;f<nf;++f){
    if(buyer[f]<0)continue;
    int a=off[f],b=off[f+1];uint64_t best[2]{UINT64_MAX,UINT64_MAX};
    for(int i=a;i<b;++i){
        if(target[i]!=1 || idx[i]<0)continue;
        auto vi=vec+int64_t(idx[i])*128;
        int nn=0;for(int h=0;h<128;++h)nn+=int(vi[h])*vi[h];
        if(!nn)continue;
        std::vector<std::array<int,2>> near[2],far[2];
        for(int j=a;j<b;++j){
            int gap=pos[j]-pos[i];
            if(!gap || std::abs(gap)>12 || target[j]!=0 || item[i]==item[j] || cat[i]!=cat[j] || idx[j]<0)continue;
            auto vj=vec+int64_t(idx[j])*128;int nd=0,dot=0;
            for(int h=0;h<128;++h){dot+=int(vi[h])*vj[h];nd+=int(vj[h])*vj[h];}
            if(!nd)continue;
            double cos=dot/std::sqrt(double(nn)*nd);
            if(cos>=.95)near[gap>0].push_back({j,std::abs(gap)});
            if(cos<.85)far[gap>0].push_back({j,std::abs(gap)});
        }
        for(int side=0;side<2;++side)for(auto n:near[side])for(auto d:far[side]){
            int mismatch=std::abs(n[1]-d[1]);
            if(mismatch>3)continue;
            // Geometry first, then a label-free deterministic tie breaker.
            uint32_t tie=uint32_t(item[i])*2654435761u+uint32_t(item[n[0]])*2246822519u+uint32_t(item[d[0]])*3266489917u;
            uint64_t priority=(uint64_t(mismatch)<<40)+(uint64_t(n[1]+d[1])<<32)+tie;
            if(priority>=best[side])continue;
            best[side]=priority;auto out=output+int64_t(f*2+side)*8;
            out[0]=item[i];out[1]=item[n[0]];out[2]=item[d[0]];out[3]=n[1];out[4]=d[1];
            out[5]=cat[i];out[6]=pos[i];out[7]=buyer[f];
        }
    }
 }
}
