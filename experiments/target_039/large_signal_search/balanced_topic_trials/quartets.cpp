#include <array>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

struct Exposure {int doc,item,node;short pos,y;};
struct Trial {int doc,outer,inner,winner,a1,b1,b2,a2,p0,p1,p2,p3;};
struct Pick {Trial row;int label;};
static_assert(sizeof(Exposure)==16&&sizeof(Trial)==48);
long long excluded_ambiguous=0;
void process(std::vector<Exposure> const& feed,std::ofstream& out){
    std::array<int,64> bypos;bypos.fill(-1);
    for(int j=0;j<int(feed.size());++j){
        int p=feed[j].pos;if(p<0||p>=64||bypos[p]>=0){++excluded_ambiguous;return;}
        bypos[p]=j;
    }
    // Select the tightest design for each unordered topic pair before using outcomes.
    // Ties prefer the earlier block, followed by the earlier inner member.
    std::unordered_map<int,Pick> picks;
    for(int span=3;span<=16;++span)for(int p=0;p+span<64;++p){
        int a=bypos[p],d=bypos[p+span];
        if(a<0||d<0)continue;auto &aa=feed[a],&dd=feed[d];
        if(aa.node<0||aa.node!=dd.node||aa.item==dd.item)continue;
        for(int h=1;h*2<span;++h){
            int b=bypos[p+h],c=bypos[p+span-h];
            if(b<0||c<0)continue;
            auto &bb=feed[b],&cc=feed[c];
            if(bb.node<0||bb.node!=cc.node||bb.node==aa.node||bb.item==cc.item)continue;
            int key=std::min(aa.node,bb.node)*4096+std::max(aa.node,bb.node);
            if(picks.count(key))continue;
            bool outer=aa.y||dd.y,inner=bb.y||cc.y;
            picks[key]={{aa.doc,aa.node,bb.node,outer,aa.item,bb.item,cc.item,dd.item,p,p+h,p+span-h,p+span},int(outer!=inner)};
        }
    }
    for(auto &it:picks)if(it.second.label)out.write((char*)&it.second.row,sizeof(Trial));
}
int main(int argc,char**argv){
    if(argc!=3)throw std::runtime_error("rows trials");
    std::ifstream input(argv[1],std::ios::binary);std::ofstream out(argv[2],std::ios::binary);
    if(!input||!out)throw std::runtime_error("input/output");
    std::vector<Exposure> feed;Exposure r;
    while(input.read((char*)&r,sizeof(r))){
        if(!feed.empty()&&r.doc!=feed.back().doc){process(feed,out);feed.clear();}
        feed.push_back(r);
    }
    if(!feed.empty())process(feed,out);
    if(!input.eof()||!out)throw std::runtime_error("IO failed");
    std::cout<<"Skipped feeds with ambiguous positions: "<<excluded_ambiguous<<"\n";
}
