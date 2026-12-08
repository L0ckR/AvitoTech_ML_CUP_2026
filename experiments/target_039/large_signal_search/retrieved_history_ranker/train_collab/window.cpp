#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
struct WindowIndex {
    const int *meta;
    const int *items[2];
    const uint8_t *kinds[2];
    std::vector<int> lookup;
    std::vector<std::vector<uint32_t>> postings;
    std::array<double,256> decay;
    WindowIndex(const int *terms,int n,const int *spans,int ns,const int *items0,const uint8_t *k0,
                const int *items1,const uint8_t *k1,int day_min,int day_max):
        meta(spans),items{items0,items1},kinds{k0,k1},lookup(static_cast<size_t>(terms[n-1])+1,-1),postings(n) {
        for (int p=0;p<256;++p) decay[p]=std::pow(.95,p);
        for (int p=0;p<n;++p) lookup[terms[p]]=p;
        for (int d=0;d<ns;++d) {
            const int *m=meta+8ull*d;
            if(m[6]>day_max || m[7]<day_min) continue;
            const int *seq=items[m[5]]+m[3];
            for(int p=0;p<m[4];++p) {
                const auto iid=static_cast<unsigned>(seq[p]);
                if(iid<lookup.size() && lookup[iid]>=0) postings[lookup[iid]].push_back((static_cast<uint32_t>(d)<<8)|p);
            }
        }
        for(auto &hits:postings) {
            if(hits.size()<=3000) continue;
            std::sort(hits.begin(),hits.end(),[&](uint32_t x,uint32_t y) {
                const int *a=meta+8ull*(x>>8),*b=meta+8ull*(y>>8);
                if(a[1]!=b[1])return a[1]>b[1];
                if(a[2]!=b[2])return a[2]>b[2];
                return (x&255u)<(y&255u);
            });
        }
    }
};
}

extern "C" void *prepare(const int *terms,int n,const int *meta,int ns,const int *items0,
                          const uint8_t *k0,const int *items1,const uint8_t *k1,int day_min,int day_max) {
    return new WindowIndex(terms,n,meta,ns,items0,k0,items1,k1,day_min,day_max);
}
extern "C" void close_index(void *handle) {delete static_cast<WindowIndex*>(handle);}

extern "C" int query(void *handle,int nf,const int *owner,const int *day,const int *clock,const int *offset,
                     const int *candidates,const int *hoff,const int *history,float *out,int64_t *audit) {
    const auto &idx=*static_cast<WindowIndex*>(handle);
    for(int f=0;f<nf;++f) {
        std::unordered_map<int,int> age;
        const int nh=hoff[f+1]-hoff[f];age.reserve(nh);
        for(int p=0;p<nh;++p){int a=history[hoff[f]+p];if(a>0)age.emplace(a,p);}
        for(int r=offset[f];r<offset[f+1];++r) {
            int c=candidates[r];
            if(c<=0 || static_cast<size_t>(c)>=idx.lookup.size() || idx.lookup[c]<0) return 1;
            double seq_score=0.;int total=0,scanned=0;
            std::array<int,4> kinds={0,0,0,0};
            int prior=0;
            for(uint32_t code:idx.postings[idx.lookup[c]]) {
                const int *d=idx.meta+8ull*(code>>8);
                if(d[6]>day[f] || d[7]<day[f])continue;
                if(d[1]>=static_cast<int64_t>(day[f])*86400-10800 || d[1]>=clock[f] || d[0]<=0) return 2;
                if(d[0]==owner[f]){++audit[0];continue;}
                const int pos=static_cast<int>(code&255u),bank=d[5];
                const auto kind=idx.kinds[bank][d[3]+pos];
                if(kind>=1 && kind<=4) ++kinds[kind-1];
                ++total;prior+=bank;
                if(age.empty() || scanned>=3000) continue;
                ++scanned;
                const int *seq=idx.items[bank]+d[3];
                double term=0;
                for(int h=std::max(0,pos-20);h<std::min(d[4],pos+21);++h){
                    if(seq[h]==c)continue;
                    auto a=age.find(seq[h]);
                    if(a!=age.end())term+=idx.decay[a->second]/std::abs(h-pos);
                }
                seq_score+=term;
            }
            if(total>16777216)return 3;
            float *x=out+8ull*r;
            x[0]=seq_score;x[1]=scanned;x[2]=seq_score/std::sqrt(1.+scanned);x[3]=total;
            for(int j=0;j<4;++j)x[j+4]=kinds[j];
            audit[1]+=prior;
            audit[2]+=prior>0;
            audit[3]+=(total>3000 && !age.empty());
        }
    }
    return 0;
}
