// Intersect two prior sets: a donor viewed a history anchor and was shown this exact candidate.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
template<class T>std::vector<T> rows(const fs::path &p) {
    auto size=fs::file_size(p);
    if(size%sizeof(T))throw std::runtime_error(p.string());
    std::vector<T> v(size/sizeof(T));std::ifstream s(p,std::ios::binary);
    if(size && !s.read((char*)v.data(),size))throw std::runtime_error(p.string());
    return v;
}
struct Visit {int term,doc,field;};
struct Query {int q,term;};
struct Exposure {int term,doc,flags,expected;};
struct Two {int term1=-1,term2=-1;float first=0,second=0;};
struct Score {float seen=0,choice=0,shuffle=0,expected=0,weighted_seen=0,weighted_real=0,weighted_sham=0,weighted_expected=0;};
int main(int argc,char**argv) {
    if(argc!=3)throw std::runtime_error("expected two roots");
    fs::path base=argv[1],root=argv[2];
    auto query=rows<Query>(base/"query.bin");
    auto hist=rows<Visit>(base/"history.bin"); // {q,term,age}
    auto lengths=rows<int>(base/"length.bin");
    auto exposures=rows<Exposure>(root/"exposures.bin");
    auto src=rows<Visit>(base/"postings.bin");
    int nt=std::max(exposures.back().term,0)+1;
    for(auto &h:src)nt=std::max(nt,h.term+1);
    for(auto &q:query)nt=std::max(nt,q.term+1);
    for(auto &h:hist)nt=std::max(nt,h.doc+1);
    std::vector<int> off(nt+1),show(nt+1);
    for(auto &v:src)++off[v.term+1];
    for(auto &v:exposures)++show[v.term+1];
    std::partial_sum(off.begin(),off.end(),off.begin());
    std::partial_sum(show.begin(),show.end(),show.begin());
    auto cur=off;
    std::vector<int> docs(src.size());
    for(auto &v:src)docs[cur[v.term]++]=v.doc;
    src.clear();src.shrink_to_fit();
    std::vector<Two> best(lengths.size());std::vector<int> touched;
    std::ofstream out(root/"responses.bin",std::ios::binary);
    size_t hh=0;
    for(size_t a=0,b;a<query.size();a=b) {
        int q=query[a].q;
        for(b=a+1;b<query.size()&&query[b].q==q;++b){}
        touched.clear();
        while(hh<hist.size()&&hist[hh].term==q) {
            auto h=hist[hh++];int t=h.doc;int degree=off[t+1]-off[t];
            float w=1.f/std::sqrt(1.f+degree)/std::sqrt(1.f+h.field/24.f);
            for(int k=off[t];k<off[t+1];++k){
                int d=docs[k];auto &z=best[d];
                if(z.term1<0)touched.push_back(d);
                if(w>z.first){z.term2=z.term1;z.second=z.first;z.term1=t;z.first=w;}
                else if(w>z.second){z.term2=t;z.second=w;}
            }
        }
        for(size_t j=a;j<b;++j) {
            Score s;int t=query[j].term;
            if(t>=0)for(int k=show[t];k<show[t+1];++k){
                auto &e=exposures[k];auto &z=best[e.doc];float w=z.term1!=t?z.first:z.second;
                if(w==0)continue;
                float prior=e.expected/1e6f;
                ++s.seen;s.choice+=e.flags&1;s.shuffle+=(e.flags>>1)&1;s.expected+=prior;
                s.weighted_seen+=w;s.weighted_real+=w*(e.flags&1);s.weighted_sham+=w*((e.flags>>1)&1);s.weighted_expected+=w*prior;
            }
            out.write((char*)&s,sizeof(s));
        }
        for(auto d:touched)best[d]=Two{};
    }
    if(!out||hh!=hist.size())throw std::runtime_error("incomplete output");
    std::cout<<query.size()<<" candidate rows\n";
}
