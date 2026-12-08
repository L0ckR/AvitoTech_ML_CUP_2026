#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

// Six published/teacher scalars and one independently held-out buyer cosine.
// Their scores are permutation statistics of the same offers in occupied slots.
constexpr int channels=7, per=5, width=channels*per+6, scenarios=8;

static void encode(const std::vector<int>& o,const float* z,const int32_t* cat,const int32_t* code,float* out){
    const int n=o.size();
    if(n<2)return;
    for(int h=0;h<channels;h++){
        double mu=0,square=0;
        for(int i:o){double v=z[i*channels+h];mu+=v;square+=v*v;}
        mu/=n;
        const double sd=std::sqrt(std::max(0.,square/n-mu*mu));
        if(sd<1e-6)continue;
        double trend=0,head=0,rough=0,neighbor=0,cum=0,high=0,prev=0;
        int head_n=std::max(1,n/5);
        for(int t=0;t<n;t++){
            const double v=(z[o[t]*channels+h]-mu)/sd;
            trend+=v*(1.-2.*t/(n-1));
            if(t<head_n)head+=v;
            if(t){rough+=std::abs(v-prev);neighbor+=v*prev;}
            cum+=v;high=std::max(high,std::abs(cum));prev=v;
        }
        out[per*h+0]=trend*std::sqrt(3./n);
        out[per*h+1]=head/std::sqrt(head_n*(1.-double(head_n)/n));
        out[per*h+2]=rough/(n-1);
        out[per*h+3]=(neighbor+1)/std::sqrt(n-1);
        out[per*h+4]=high/std::sqrt(n);
    }
    for(int key=0;key<3;key++){
        int matches=0,lag=0;
        auto equal=[&](int p,int q){
            if(key==0)return cat[p]==cat[q];
            return code[p]>=0 && code[q]>=0 && (key==1?(code[p]/64==code[q]/64):(code[p]==code[q]));
        };
        for(int j=1;j<n;j++){
            matches+=equal(o[j],o[j-1]);
            if(j>1)lag+=equal(o[j],o[j-2]);
        }
        out[35+2*key]=double(matches)/(n-1);
        out[36+2*key]= n>2 ? double(lag)/(n-2):0.;
    }
}

extern "C" void calculate(int nf,const int64_t* off,const int32_t* feed,const int32_t* pos,
     const float* raw,const int32_t* cat,const int32_t* code,float* out){
    for(int f=0;f<nf;f++){
        const int x=off[f], n=off[f+1]-x;
        std::mt19937 gen(uint32_t(feed[f])^137860001u);
        std::vector<int> orig;
        for(int i=x;i<x+n;i++) if(pos[i]<pos[x+n-1]-2)orig.push_back(i);
        std::vector<int> assignment=orig;
        std::shuffle(assignment.begin(),assignment.end(),gen);
        std::vector<int> a(assignment.begin(),assignment.begin()+assignment.size()/2);
        std::vector<int> b(assignment.begin()+assignment.size()/2,assignment.end());
        std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
        auto put=[&](int j,const std::vector<int>& o){encode(o,raw,cat,code,out+(f*scenarios+j)*width);};
        put(0,orig);
        auto r=orig; std::shuffle(r.begin(),r.end(),gen);put(1,r);
        r=orig;std::shuffle(r.begin(),r.end(),gen);put(2,r);
        put(3,a);std::shuffle(a.begin(),a.end(),gen);put(4,a);
        put(5,b);std::shuffle(b.begin(),b.end(),gen);put(6,b);
        std::vector<int> slot(r.size());std::iota(slot.begin(),slot.end(),0);
        std::shuffle(slot.begin(),slot.end(),gen);slot.resize(slot.size()/2);std::sort(slot.begin(),slot.end());
        std::vector<int> ranked; for(int j:slot)ranked.push_back(r[j]);
        std::stable_sort(ranked.begin(),ranked.end(),[&](int l,int h){return raw[l*channels]>raw[h*channels];});
        for(size_t j=0;j<slot.size();j++)r[slot[j]]=ranked[j];
        put(7,r);
    }
}
