// Join two groups only when every common, observed buyer gave both groups the same f1.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <set>
#include <unordered_map>
#include <vector>
#include <iostream>
int main(int argc,char**argv) {
    if(argc!=5) return 2;
    size_t n=std::stoul(argv[1]);
    std::vector<std::unordered_map<int,int>> evidence(n);
    std::vector<int> parent(n);
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](int k){while(parent[k]!=k){parent[k]=parent[parent[k]];k=parent[k];}return k;};
    int32_t row[3]; std::ifstream obs(argv[2],std::ios::binary);
    while(obs.read(reinterpret_cast<char*>(row),sizeof(row))){
        auto [it,add]=evidence.at(row[0]).try_emplace(row[1],row[2]);
        if(!add && it->second!=row[2])it->second=-1;
    }
    if(!obs.eof()||obs.gcount())return 3;
    int32_t edge[2]; std::ifstream edges(argv[3],std::ios::binary);
    int conflicts=0,merged=0;
    while(edges.read(reinterpret_cast<char*>(edge),sizeof(edge))){
        int a=root(edge[0]),b=root(edge[1]); if(a==b)continue;
        if(evidence[a].size()<evidence[b].size())std::swap(a,b);
        bool ok=true;
        for(auto [feed,value]:evidence[b]){
            auto it=evidence[a].find(feed);
            if(it!=evidence[a].end() && (it->second!=value||value<0)){ok=false;break;}
        }
        if(!ok){++conflicts;continue;}
        evidence[a].insert(evidence[b].begin(),evidence[b].end());
        std::unordered_map<int,int>().swap(evidence[b]);parent[b]=a;++merged;
    }
    if(!edges.eof()||edges.gcount())return 4;
    for(size_t i=0;i<n;++i)parent[i]=root(i);
    std::ofstream out(argv[4],std::ios::binary);
    out.write(reinterpret_cast<char*>(parent.data()),n*sizeof(int32_t));
    std::cout<<"Merged "<<merged<<", rejected "<<conflicts<<" contradictory edges\n";
    return out.good()?0:5;
}
