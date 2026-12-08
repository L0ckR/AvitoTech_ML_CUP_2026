// Connect exact offered listings seen by the same independent buyer before the impression.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Edge {int i,j; float mass,personal;};
struct Link {int item,prev;};
extern "C" int network(int feeds,int buyers,const int64_t* ip,const int* items,const int64_t* hp,
                       const int* history,const int64_t* ptr,const int* docs,const int* blocked,
                       const char* path,float* meta) {
    auto file=std::fopen(path,"wb");
    if (!file) return 1;
    std::vector<int> head(buyers,-1), active, stamp(buyers,-1);
    std::vector<std::array<int,3>> anchors(buyers);
    std::vector<Link> list;
    std::vector<int> local;
    std::vector<float> weight,personal;
    std::vector<Edge> edges;
    for(int g=0;g<feeds;g++) {
        int first=ip[g],n=ip[g+1]-first;
        weight.assign(n*n,0.); personal.assign(n*n,0.);
        active.clear();list.clear();edges.clear();
        for(auto z=hp[g];z<hp[g+1];++z) {
            int t=history[z];
            if(t<0) continue;
            for(auto k=ptr[t];k<ptr[t+1];k++) {
                int d=docs[k];
                if(d==blocked[g]) continue;
                if(stamp[d]!=g) {stamp[d]=g;anchors[d]={t,-1,-1};}
                else if(t!=anchors[d][0] && t!=anchors[d][1]) {
                    if(anchors[d][1]<0) anchors[d][1]=t;
                    else anchors[d][2]=t;
                }
            }
        }
        for(int i=0;i<n;i++){
            int t=items[first+i]; if(t<0) continue;
            for(auto k=ptr[t];k<ptr[t+1];k++){
                int d=docs[k]; if(d==blocked[g]) continue;
                meta[(first+i)*2]++;
                if(stamp[d]==g && (anchors[d][0]!=t || anchors[d][1]>=0)) meta[(first+i)*2+1]++;
                if(head[d]<0) active.push_back(d);
                list.push_back({i,head[d]});head[d]=int(list.size()-1);
            }
        }
        for(int d:active) {
            local.clear();
            for(int z=head[d];z>=0;z=list[z].prev) local.push_back(list[z].item);
            head[d]=-1;
            if(local.size()<2) continue;
            float w=1.f/(local.size()-1);
            for(int i:local) for(int j:local) if(j>i) {
                weight[i*n+j]+=w;
                if(stamp[d]==g) for(int t:anchors[d]) {
                    if(t>=0 && t!=items[first+i] && t!=items[first+j]) {personal[i*n+j]+=w;break;}
                }
            }
        }
        for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(weight[i*n+j]>0)
            edges.push_back({first+i,first+j,weight[i*n+j],personal[i*n+j]});
        if(!edges.empty() && std::fwrite(edges.data(),sizeof(Edge),edges.size(),file)!=edges.size()) {
            std::fclose(file);return 2;
        }
    }
    return std::fclose(file);
}
