#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
struct Edge {int term,doc;};
struct Query {int q,term,half;};
struct Result {int q,half,arm,doc,hits;float weight;};
template<class T> std::vector<T> read(const std::string& path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    if(!in || in.tellg()%sizeof(T)!=0)throw std::runtime_error(path);
    std::vector<T> v(in.tellg()/sizeof(T)); in.seekg(0); in.read((char*)v.data(),v.size()*sizeof(T)); return v;
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::string base=std::string(argv[1])+"/";
    auto edges=read<Edge>(base+"edges.bin");auto q=read<Query>(base+"queries.bin");auto lengths=read<int>(base+"sizes.bin");
    int terms=0;for(auto x:q)terms=std::max(terms,x.term+1);
    std::vector<int> df(terms), offsets(terms+1);
    for(auto x:edges)++df.at(x.term);
    for(int t=0;t<terms;t++)offsets[t+1]=offsets[t]+(df[t]<=2000?df[t]:0);
    auto cursor=offsets;std::vector<int> index(offsets.back());
    for(auto x:edges)if(df[x.term]<=2000)index[cursor[x.term]++]=x.doc;
    std::vector<Edge>().swap(edges);
    std::vector<int> count(lengths.size());std::vector<float> sum(lengths.size()),idf(terms);std::vector<int> touched;
    for(int t=0;t<terms;t++)idf[t]=std::log((lengths.size()+1.)/(df[t]+1.));
    std::ofstream out(base+"neighbors.bin",std::ios::binary);
    for(size_t a=0,b;a<q.size();a=b){
        for(b=a+1;b<q.size() && q[b].q==q[a].q;b++){}
        for(int target=0;target<2;target++){
            for(size_t j=a;j<b;j++){
                if(q[j].half==target)continue;
                int t=q[j].term;
                for(int k=offsets[t];k<offsets[t+1];k++){
                    int d=index[k]; if(count[d]++==0)touched.push_back(d);sum[d]+=idf[t];
                }
            }
            std::vector<Result> pool[2];
            for(int d:touched){
                int arm=count[d]>=2?0:1;
                float weight=sum[d]*std::sqrt(count[d])/std::pow(std::max(1,lengths[d]),.35);
                pool[arm].push_back({q[a].q,target,arm,d,count[d],weight});count[d]=0;sum[d]=0;
            }
            touched.clear();
            for(auto &v:pool){
                size_t take=std::min<size_t>(v.size(),32);
                std::partial_sort(v.begin(),v.begin()+take,v.end(),[](auto&u,auto&v){
                    return u.weight!=v.weight?u.weight>v.weight:u.doc<v.doc;
                });
                out.write((char*)v.data(),take*sizeof(Result));
            }
        }
    }
    std::cout<<"terms="<<terms<<" filtered_edges="<<index.size()<<" donors="<<lengths.size()<<"\n";
}
