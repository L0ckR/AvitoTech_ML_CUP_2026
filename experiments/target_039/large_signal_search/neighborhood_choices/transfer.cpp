#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <vector>
template<class T> std::vector<T> read(const std::string& file){
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    if(!in || in.tellg()%sizeof(T))throw std::runtime_error(file);
    std::vector<T> v(in.tellg()/sizeof(T));in.seekg(0);in.read((char*)v.data(),v.size()*sizeof(T));return v;
}
struct Record {int q,arm,doc,age,primary,hits;};
struct Event {int item,node,flags;};
struct Topic {int q,item,node;};
struct Stats {float after=0,before=0,rotated=0;};
uint32_t digest(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
int main(int argc,char**argv){
    if(argc!=2&&argc!=3)return 2;bool distinct=argc==3&&std::string(argv[2])=="--multi-topic";bool lag=argc==3&&std::string(argv[2])=="--lag4";std::string dir=std::string(argv[1])+"/";
    std::vector<int> timestamps;if(lag)timestamps=read<int>(dir+"donor-time.bin");
    auto rec=read<Record>(dir+"neighbors.bin");auto off=read<int64_t>(dir+"donor-offset.bin");auto event=read<Event>(dir+"donor-events.bin");auto cand=read<Topic>(dir+"query.bin");auto hist=read<Topic>(dir+"query-history.bin");std::ofstream dest(dir+(lag?"scores-lag.bin":distinct?"scores-multiple-topics.bin":"scores.bin"),std::ios::binary);size_t nh=0,nr=0;
    int d=54*64;long long turns=0;
    for(size_t a=0,b;a<cand.size();a=b){
        int q=cand[a].q;for(b=a+1;b<cand.size()&&cand[b].q==q;++b){}
        std::unordered_set<int> banned,known;std::unordered_map<int,int> query_topics;
        for(size_t j=a;j<b;j++)banned.insert(cand[j].item);
        while(nh<hist.size()&&hist[nh].q==q){banned.insert(hist[nh].item);known.insert(hist[nh].node);if(distinct&&hist[nh].node>=0)query_topics[hist[nh].item]=hist[nh].node;++nh;}
        std::vector<Stats> votes[2]={std::vector<Stats>(d),std::vector<Stats>(d)};int used=0;int groups=0;
        while(nr<rec.size()&&rec[nr].q==q){
            const Record *r=&rec[nr];nr+=2;if(r[0].q!=r[1].q||r[0].arm!=0||r[1].arm!=1||r[0].primary!=r[1].primary)throw std::runtime_error("control alignment");
            if(lag&&(timestamps[r[0].doc]>=1789257600||timestamps[r[1].doc]>=1789257600))continue;
            if(distinct){
                int first=-1;bool multiple=false;
                for(int64_t j=off[r[0].doc];j<off[r[0].doc+1];++j){
                    auto own=query_topics.find(event[j].item);if(own==query_topics.end())continue;
                    if(first<0)first=own->second;else if(first!=own->second){multiple=true;break;}}
                if(!multiple)continue;
            }
            int width=16;for(int arm:{0,1}){const auto&z=r[arm];width=std::min<int>(width,std::min<int>(z.age,off[z.doc+1]-off[z.doc]-1-z.age));}
            if(width<3)throw std::runtime_error("invalid event windows");
            std::vector<int> categories[2][2];bool accept=true;
            for(int arm:{0,1}){const auto&z=r[arm];auto mid=off[z.doc]+z.age;for(int side:{0,1}){
                std::array<int,16> seen{};int n=0;
                for(int gap=1;gap<=width;++gap){const auto&e=event[mid+(side?gap:-gap)];if(e.node<0||e.item<=0||banned.count(e.item)||std::find(seen.begin(),seen.begin()+n,e.item)!=seen.begin()+n)continue;
                    seen[n++]=e.item;categories[arm][side].push_back(e.node);}
                accept=accept&&!categories[arm][side].empty();
            }}
            ++groups;if(!accept)continue;++used;
            for(int arm:{0,1}){
                const int swap=digest(uint32_t(r[arm].doc)^0x283cbd21u)&1u;
                for(int side:{0,1}){auto &sub=categories[arm][side];float w=1.f/sub.size();
                    for(int n:sub){auto&stat=votes[arm][n];if(side)stat.before+=w;else stat.after+=w;if(side==swap)stat.rotated+=w;}
                }
            }
        }
        turns+=used;
        std::vector<Stats> broad[2]={std::vector<Stats>(54),std::vector<Stats>(54)};
        Stats novel[2];
        for(int arm:{0,1})for(int n=0;n<d;++n){auto &c=broad[arm][n/64];const auto &v=votes[arm][n];c.after+=v.after;c.before+=v.before;c.rotated+=v.rotated;
            if(!known.count(n)){novel[arm].after+=v.after;novel[arm].before+=v.before;novel[arm].rotated+=v.rotated;}}
        for(size_t j=a;j<b;j++){int node=cand[j].node;std::array<float,22> out{};out[0]=used;out[1]=groups;out[2]=node>=0&&known.count(node);out[3]=0;
            if(node>=0)for(int arm:{0,1}){auto &v=votes[arm][node];int s=4+3*arm;out[s]=v.after/std::max(1,used);out[s+1]=v.before/std::max(1,used);out[s+2]=v.rotated/std::max(1,used);auto&c=broad[arm][node/64];s=10+3*arm;out[s]=c.after/std::max(1,used);out[s+1]=c.before/std::max(1,used);out[s+2]=c.rotated/std::max(1,used);}
            for(int arm:{0,1}){int s=16+3*arm;out[s]=novel[arm].after/std::max(1,used);out[s+1]=novel[arm].before/std::max(1,used);out[s+2]=novel[arm].rotated/std::max(1,used);}
            dest.write((char*)out.data(),out.size()*sizeof(float));}
    }
    if(nr!=rec.size()||nh!=hist.size())throw std::runtime_error("source stream order");
    std::cout<<"Matched organic temporal comparisons used for queries: "<<turns<<"\n";
}
