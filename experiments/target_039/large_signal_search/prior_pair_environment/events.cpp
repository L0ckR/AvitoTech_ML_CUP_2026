#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

// Only keys in the panel graph are indexed; the lower-degree endpoint is the anchor.
struct Link {int other, edge, cat; bool anchor_is_a;};
struct Entry {int pos, cat, occur;};
static std::unordered_map<int,std::vector<Link>> adj;
static std::unordered_map<int,bool> node;
static FILE *out;
static constexpr uint32_t salt[]={0xa51d7eb7,0x3fe82a1b,0x75a0e316};
static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16);
}
extern "C" int init(int n,const int *a,const int *b,const int *c,const char *path){
    std::unordered_map<int,int> deg;
    for(int i=0;i<n;i++){deg[a[i]]++;deg[b[i]]++;}
    for(int i=0;i<n;i++){
        bool left=deg[a[i]]<=deg[b[i]];
        adj[left?a[i]:b[i]].push_back({left?b[i]:a[i],i,c[i],left});
        node[a[i]]=true;node[b[i]]=true;
    }
    out=fopen(path,"wb"); return out!=nullptr;
}
extern "C" int scan(int n,const int *ofs,const int *item,const int *cat,const int *pos,const int *feed,const int *time){
    int rows=0;
    std::unordered_map<int,Entry> seen; seen.reserve(128);
    std::vector<int> anchors; anchors.reserve(128);
    for(int j=0;j<n;j++){
        seen.clear();anchors.clear();
        std::array<int,256> counts{};
        int maxpos=-1;
        for(int l=ofs[j];l<ofs[j+1];l++){
            int id=item[l],c=cat[l];if(c>=0&&c<256)counts[c]++;
            maxpos=std::max(maxpos,pos[l]);
            if(!node.count(id))continue;
            auto [it,inserted]=seen.emplace(id,Entry{pos[l],c,1});
            if(!inserted){it->second.occur++;continue;}
            if(adj.count(id))anchors.push_back(id);
        }
        bool hashed=false;
        std::array<std::array<std::pair<uint32_t,int>,3>,3> top{};
        for(int id:anchors){
            auto e=seen.at(id);
            if(e.occur!=1||e.pos>maxpos-4)continue;
            for(const auto &edge:adj.at(id)){
                if(e.cat!=edge.cat)continue;
                auto other=seen.find(edge.other);if(other==seen.end())continue;
                auto r=other->second;if(r.cat!=e.cat||r.occur!=1||r.pos>maxpos-4)continue;
                if(!hashed){
                    for(auto &v:top)for(auto &x:v)x={UINT32_MAX,-1};
                    for(int l=ofs[j];l<ofs[j+1];l++) if(item[l]>0){
                        for(int h=0;h<3;h++){
                            auto &v=top[h];auto x=std::make_pair(hash32(uint32_t(item[l])^salt[h]),item[l]);
                            if(x>=v[2]||x==v[1]||x==v[0]) continue;
                            v[2]=x;if(v[2]<v[1])std::swap(v[2],v[1]);if(v[1]<v[0])std::swap(v[0],v[1]);
                        }
                    }
                    hashed=true;
                }
                int dom=-1,ncomp=0;
                for(int c=0;c<256;c++) if(c!=e.cat&&counts[c]>ncomp){dom=c;ncomp=counts[c];}
                int32_t row[13]={edge.edge,feed[j],time[j],(e.pos<r.pos)==edge.anchor_is_a,
                            std::min(e.pos,r.pos),std::max(e.pos,r.pos),ofs[j+1]-ofs[j],counts[e.cat]-2,dom,ncomp,-1,-1,-1};
                for(int h=0;h<3;h++)for(auto x:top[h])if(x.second!=id&&x.second!=edge.other){row[10+h]=x.second;break;}
                fwrite(row,sizeof(row),1,out);rows++;
            }
        }
    }
    return rows;
}
extern "C" void finish(){fclose(out);}
