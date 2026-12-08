#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Event {int32_t term,doc;int16_t pos,size;uint8_t cat,y,pad[2];};
static_assert(sizeof(Event)==16);
struct Set {int32_t term,chosen,controls[5];};
using Candidate=std::pair<float,int>;

extern "C" long long match(const Event* raw,long long n,const int* ts,const uint8_t* permitted,
                          int cut,const char* file) {
    std::vector<Event> data;
    for(long long i=0;i<n;++i)if(ts[raw[i].doc]<cut && permitted[raw[i].term])data.push_back(raw[i]);
    std::sort(data.begin(),data.end(),[](const Event& a,const Event& b) {
        if(a.term!=b.term)return a.term<b.term;
        if(a.pos!=b.pos)return a.pos<b.pos;
        return a.doc<b.doc;
    });
    FILE* output=std::fopen(file,"wb");
    if(!output)return -1;
    long long total=0;
    for(size_t first=0;first<data.size();) {
        size_t end=first+1;while(end<data.size()&&data[end].term==data[first].term)++end;
        std::vector<int> positive,neg;
        for(size_t j=first;j<end;++j)(data[j].y?positive:neg).push_back(int(j));
        if(positive.empty()||neg.empty()) {first=end;continue;}
        // All query-specific nuisance constraints are applied before assignment of independent controls.
        std::vector<std::vector<Candidate>> closest(positive.size());
        for(size_t j=0;j<positive.size();++j) {
            const Event& p=data[positive[j]];
            int radius=std::min(8,std::max(2,(p.pos+5)/10));
            auto it=std::lower_bound(neg.begin(),neg.end(),p.pos-radius,[&](int at,int v){return data[at].pos<v;});
            for(;it!=neg.end()&&data[*it].pos<=p.pos+radius;++it) {
                const Event& c=data[*it];
                const int gap=std::abs(ts[p.doc]-ts[c.doc]);
                if(c.cat!=p.cat||gap>172800||c.doc==p.doc)continue;
                double len=std::abs(std::log((c.size+10.)/(p.size+10.)));
                if(len>std::log(1.5))continue;
                float distance=std::abs(c.pos-p.pos)/float(radius)+gap/172800.f+len/std::log(1.5);
                closest[j].emplace_back(distance,*it);
            }
            auto& potential=closest[j];
            if(potential.size()>25) {
                std::nth_element(potential.begin(),potential.begin()+25,potential.end());potential.resize(25);
            }
            std::sort(potential.begin(),potential.end());
        }
        std::vector<uint8_t> used(end-first,0);
        std::vector<Set> results(positive.size());
        for(size_t j=0;j<results.size();++j)results[j]={data[first].term,data[positive[j]].doc,{-1,-1,-1,-1,-1}};
        for(int round=0;round<5;++round)for(size_t j=0;j<positive.size();++j) {
            if(round && results[j].controls[round-1]<0)continue;
            for(auto [distance,at]:closest[j]) {
                if(used[at-first])continue;
                used[at-first]=1;results[j].controls[round]=data[at].doc;break;
            }
        }
        for(auto& set:results)if(set.controls[0]>=0) {
            if(std::fwrite(&set,sizeof(set),1,output)!=1)return -2;
            ++total;
        }
        first=end;
    }
    std::fclose(output);return total;
}

static inline double proximity(const int8_t* q1,const int8_t* q2,const int8_t* b1,const int8_t* b2,int doc) {
    int u=0,h=0;
    b1+=size_t(doc)*32;b2+=size_t(doc)*32;
    for(int k=0;k<32;++k) {u+=int(q1[k])*int(b1[k]);h+=int(q2[k])*int(b2[k]);}
    return std::exp((u+h)*(1.5/(127.*127.)));
}

extern "C" void score(int n,const int* group,const int* term,const int8_t* users,const int8_t* histories,
                     const int8_t* donors,const int8_t* states,const int64_t* offsets,const Set* rr,float* out) {
    for(int j=0;j<n;++j) {
        int k=term[j];out[j]=0.f;
        if(k<0 || offsets[k]==offsets[k+1])continue;
        const auto* u=users+size_t(group[j])*32;const auto* h=histories+size_t(group[j])*32;
        double yes=4.,no=4.;
        for(int64_t i=offsets[k];i<offsets[k+1];++i){
            const auto& r=rr[i];
            yes+=proximity(u,h,donors,states,r.chosen);
            double v=0.;int m=0;
            for(int a:r.controls) {if(a<0)break;v+=proximity(u,h,donors,states,a);++m;}
            no+=v/m;
        }
        out[j]=std::log(yes/no);
    }
}
