#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#pragma pack(push,1)
struct Row {int32_t item,doc;int16_t pos,size;int8_t cat,target;float x[5];};
#pragma pack(pop)
static_assert(sizeof(Row)==34);
static int bin(int n){return n<=50?0:n<120?1:2;}
extern "C" void match(int items,const int64_t* offset,const Row* obs,const int32_t* time,int32_t* out) {
    #pragma omp parallel for num_threads(3) schedule(dynamic,512)
    for(int ii=0;ii<items;ii++){
        int a=offset[ii], b=offset[ii+1];if(b-a<2)continue;
        std::vector<int> cases,controls;
        for(int j=a;j<b;j++){if(obs[j].target)cases.push_back(j);else controls.push_back(j);}
        if(cases.empty()||controls.empty())continue;
        auto chron=[&](int l,int r){if(time[obs[l].doc]!=time[obs[r].doc])return time[obs[l].doc]<time[obs[r].doc];return obs[l].doc<obs[r].doc;};
        std::sort(cases.begin(),cases.end(),chron);std::sort(controls.begin(),controls.end(),chron);
        std::vector<char> used(controls.size());
        for(int u:cases){
            const Row& up=obs[u];int t=time[up.doc],best=-1;double best_cost=1.e30;
            auto start=std::lower_bound(controls.begin(),controls.end(),t-86400,[&](int k,int tt){return time[obs[k].doc]<tt;});
            for(auto it=start;it!=controls.end();++it){int v=*it;const Row& vp=obs[v];int j=it-controls.begin(), dt=time[vp.doc]-t;
                if(dt>86400)break;
                if(used[j]||up.doc==vp.doc||up.cat!=vp.cat||bin(up.size)!=bin(vp.size)||std::max(up.size,vp.size)>2*std::min(up.size,vp.size))continue;
                int dp=std::abs(up.pos-vp.pos);if(dp>5)continue;
                double cost=dp+std::abs(dt)/28800.+std::abs(std::log(double(up.size)/vp.size));
                if(cost<best_cost){best=j;best_cost=cost;}
            }
            if(best>=0){out[u]=controls[best];used[best]=1;}
        }
    }
}
