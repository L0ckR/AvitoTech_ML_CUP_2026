#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
struct Neighbor {int q,half,arm,doc,hits;float weight;};
struct Query {int q,item,node,half;};
struct Offer {int doc,item,node,flags;float expected;};
struct Signals {float expected,real,rotated,opportunities;};
template<class T> std::vector<T> read(const std::string& file){
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in||in.tellg()%sizeof(T)!=0)throw std::runtime_error(file);
    std::vector<T> ret(in.tellg()/sizeof(T));in.seekg(0);in.read((char*)ret.data(),ret.size()*sizeof(T));return ret;
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::string path=std::string(argv[1])+"/";
    auto near=read<Neighbor>(path+"neighbors.bin");auto query=read<Query>(path+"rows.bin");
    auto offsets=read<int64_t>(path+"offsets.bin");auto offers=read<Offer>(path+"offers.bin");
    std::vector<double> predicted(offsets.size()-1);std::vector<int> positives(predicted.size());
    for(auto &x:offers){predicted.at(x.doc)+=x.expected; positives[x.doc]+=(x.flags>>1)&1;}
    std::ofstream out(path+"scores.bin",std::ios::binary);size_t nb=0;long long used=0,exact_removed=0;
    for(size_t a=0,b;a<query.size();a=b){
        for(b=a+1;b<query.size()&&query[b].q==query[a].q;b++){}
        std::unordered_set<int> excluded;for(size_t j=a;j<b;++j)excluded.insert(query[j].item);
        std::unordered_map<int,Signals> arms[2][2];float maxweight[2][2]={};
        while(nb<near.size()&&near[nb].q==query[a].q){
            auto &x=near[nb++];auto &dict=arms[x.half][x.arm];
            float &hi=maxweight[x.half][x.arm];hi=std::max(hi,x.weight);
            double w=x.weight/hi;
            for(int64_t j=offsets[x.doc];j<offsets[x.doc+1];j++){
                const auto &s=offers[j];if(s.doc!=x.doc)throw std::runtime_error("invalid document range");
                if((s.flags&1)!=x.half||s.node<0||s.item<=0)continue;
                if(excluded.count(s.item)){++exact_removed;continue;}
                auto &acc=dict[s.node];acc.expected+=w*s.expected/predicted[x.doc];
                acc.real+=w*((s.flags>>1)&1)/std::max(1,positives[x.doc]);
                acc.rotated+=w*((s.flags>>2)&1)/std::max(1,positives[x.doc]);
                acc.opportunities+=w; ++used;
            }
        }
        for(size_t j=a;j<b;j++)for(int arm=0;arm<2;arm++){
            Signals result{};auto &dict=arms[query[j].half][arm];auto found=dict.find(query[j].node);
            if(found!=dict.end())result=found->second;
            out.write((char*)&result,sizeof(result));
        }
    }
    if(nb!=near.size())throw std::runtime_error("unused neighbors");
    std::cout<<"Neighbor offers used: "<<used<<" exact shared offers excluded: "<<exact_removed<<"\n";
}
