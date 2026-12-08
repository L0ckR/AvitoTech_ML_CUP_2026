#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
template<class T> std::vector<T> read(const std::string& file){
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in || in.tellg()%sizeof(T))throw std::runtime_error(file);
    std::vector<T> v(in.tellg()/sizeof(T));in.seekg(0);in.read((char*)v.data(),v.size()*sizeof(T));return v;
}
struct Posting {int term,doc,code;};
struct Hist {int q,term,age;};
struct Visit {int doc,age;};
struct Match {int n=0,first=-1,age=255;float w1=0,w2=0;};
struct Output {int q,arm,doc,age,primary,hits;};
int main(int argc,char**argv){
    if(argc!=3)return 2;
    std::string src=argv[1],out=argv[2];
    auto p=read<Posting>(src+"/postings.bin");auto h=read<Hist>(src+"/history.bin");auto len=read<int>(src+"/length.bin");
    int nt=1;for(auto &r:p)nt=std::max(nt,r.term+1);for(auto&r:h)nt=std::max(nt,r.term+1);
    std::vector<int> off(nt+1,0);for(auto&r:p)++off[r.term+1];
    std::partial_sum(off.begin(),off.end(),off.begin());auto next=off;
    std::vector<Visit> docs(p.size());for(auto&r:p)docs[next[r.term]++]={r.doc,r.code&255};p.clear();p.shrink_to_fit();
    std::vector<Match> hit(len.size());std::ofstream stream(out+"/neighbors.bin",std::ios::binary);
    long long links=0;int multigroups=0,paired=0;
    for(size_t b=0,e;b<h.size();b=e){
        for(e=b+1;e<h.size()&&h[e].q==h[b].q;++e){}
        std::vector<int> touched;
        for(size_t j=b;j<e;++j){
            const auto &v=h[j];int degree=off[v.term+1]-off[v.term];
            float w=1.f/std::sqrt(1.f+degree)/std::sqrt(1.f+v.age/32.f);
            for(int z=off[v.term];z<off[v.term+1];++z){
                auto&r=docs[z];auto&m=hit[r.doc];if(!m.n)touched.push_back(r.doc);
                ++m.n;m.age=std::min(m.age,r.age);
                if(w>m.w1){m.w2=m.w1;m.w1=w;m.first=v.term;}else if(w>m.w2)m.w2=w;
            }
        }
        std::unordered_map<int,std::vector<int>> single;std::vector<int> multi;
        for(int doc:touched){auto&m=hit[doc];if(std::min(m.age,len[doc]-1-m.age)<3)continue;
            if(m.n==1)single[m.first].push_back(doc);else multi.push_back(doc);}
        if(!multi.empty())++multigroups;
        std::sort(multi.begin(),multi.end(),[&](int a,int b){
            const auto &x=hit[a],&y=hit[b];float xa=x.w2*std::sqrt(x.w1)*(1.f+.08f*std::min(4,x.n-2)),ya=y.w2*std::sqrt(y.w1)*(1.f+.08f*std::min(4,y.n-2));
            return xa!=ya?xa>ya:a<b;});
        int chosen=0;std::unordered_set<int> used;
        for(auto doc:multi){
            auto&m=hit[doc];auto pos=single.find(m.first);if(pos==single.end())continue;
            int best=-1;float low=1e5;
            for(int alt:pos->second){if(used.count(alt))continue;
                float cost=std::abs(std::log1p(hit[alt].age)-std::log1p(m.age))+.5f*std::abs(std::log1p(len[alt])-std::log1p(len[doc]));
                if(cost<low||(cost==low&&alt<best)){best=alt;low=cost;}}
            if(best<0)continue;used.insert(best);
            Output rows[2]={{h[b].q,0,doc,m.age,m.first,m.n},{h[b].q,1,best,hit[best].age,m.first,1}};
            stream.write((char*)rows,sizeof(rows));if(++chosen==32)break;
        }
        if(chosen)++paired;links+=chosen;
        for(int doc:touched)hit[doc]=Match{};
    }
    std::cout<<multigroups<<" groups with multiple anchors, "<<paired<<" with matched single, "<<links<<" donor pairs\n";
}
