#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Return the two exact post-period labels without ever using a source donor in either.
extern "C" void future_labels(int queries,int donors,const int64_t* hp,const int* hist,
    const int64_t* ip,const int* items,const int64_t* ptr,const int* edges,
    const int* fold,uint8_t* out) {
    std::vector<int> last(donors,-1), first(donors,-1);
    for(int q=0;q<queries;++q){
        for(int64_t j=hp[q];j<hp[q+1];++j){
            int h=hist[j]; if(h<0)continue;
            for(int64_t k=ptr[h];k<ptr[h+1];++k){
                int d=edges[k]; if(fold[d]<0)continue;
                if(last[d]!=q){ last[d]=q;first[d]=h; }
                else if(first[d]!=h)first[d]=-2;
            }
        }
        for(int64_t i=ip[q];i<ip[q+1];++i){
            int v=items[i]; if(v<0)continue;
            for(int64_t k=ptr[v];k<ptr[v+1];++k){
                int d=edges[k]; if(fold[d]>=0 && last[d]==q && first[d]!=v)out[2*i+fold[d]]=1;
            }
        }
    }
}

constexpr int widths[5]={4,68,2052,68,2052};

extern "C" void forecast(int queries,int donors,int terms,const int64_t* hp,const int* hist,
    const int64_t* ip,const int* items,const int64_t* ptr,const int* edges,
    const int* active,const int* state,const int* sham,const int* depth,float* output) {
    using Cells=std::array<int,5>;
    std::vector<Cells> cell(donors);
    std::array<std::vector<int>,5> total,hit,rare;
    std::array<std::vector<double>,5> prop,rareprop;
    for(int z=0;z<5;++z){
        total[z].resize(widths[z]);hit[z].resize(widths[z]);rare[z].resize(widths[z]);
        prop[z].resize(widths[z]);rareprop[z].resize(widths[z]);
    }
    for(int d=0;d<donors;++d){
        if(!active[d])continue;
        cell[d]={depth[d],(state[d]/32)*4+depth[d],state[d]*4+depth[d],
                 (sham[d]/32)*4+depth[d],sham[d]*4+depth[d]};
        for(int z=0;z<5;++z)++total[z][cell[d][z]];
    }
    std::vector<int> degree(terms),last(donors,-1),first(donors,-1),rareLast(donors,-1),history(terms,-1);
    for(int v=0;v<terms;++v)for(int64_t k=ptr[v];k<ptr[v+1];++k)degree[v]+=active[edges[k]];
    for(int q=0;q<queries;++q){
        for(int z=0;z<5;++z){std::fill(hit[z].begin(),hit[z].end(),0);std::fill(rare[z].begin(),rare[z].end(),0);}
        int seen=0,seenRare=0,nh=0;
        for(int64_t j=hp[q];j<hp[q+1];++j){
            int h=hist[j];if(h<0 || history[h]==q)continue;
            history[h]=q; ++nh;
            for(int64_t k=ptr[h];k<ptr[h+1];++k){
                int d=edges[k];if(!active[d])continue;
                if(last[d]!=q){
                    last[d]=q;first[d]=h;++seen;
                    for(int z=0;z<5;++z)++hit[z][cell[d][z]];
                }else if(first[d]!=h)first[d]=-2;
                if(degree[h]<=32 && rareLast[d]!=q){
                    rareLast[d]=q;++seenRare;
                    for(int z=0;z<5;++z)++rare[z][cell[d][z]];
                }
            }
        }
        for(int z=0;z<5;++z)for(int g=0;g<widths[z];++g){
            const int den=std::max(1,total[z][g]);
            prop[z][g]=double(hit[z][g])/den;rareprop[z][g]=double(rare[z][g])/den;
        }
        for(int64_t i=ip[q];i<ip[q+1];++i){
            float* row=output+18*i;
            int v=items[i];
            row[0]=seen;row[1]=seenRare;row[2]=nh;row[3]=ip[q+1]-ip[q];
            if(v<0)continue;
            row[4]=degree[v];row[5]=history[v]==q;
            // Exact labels always exclude self-item matches. Proxy uses only rows with row[5] == 0.
            int matches=0,matchRare=0;
            double sums[5]={},sumRare[5]={};
            for(int64_t k=ptr[v];k<ptr[v+1];++k){
                int d=edges[k];if(!active[d])continue;
                if(last[d]==q && first[d]!=v)++matches;
                if(rareLast[d]==q && first[d]!=v)++matchRare;
                for(int z=0;z<5;++z){
                    sums[z]+=prop[z][cell[d][z]];sumRare[z]+=rareprop[z][cell[d][z]];
                }
            }
            row[6]=matches;row[7]=matchRare;
            for(int z=0;z<5;++z){row[8+2*z]=sums[z];row[9+2*z]=sumRare[z];}
        }
    }
}
