#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int dim=32, cap=12, width=15;
using Chosen = std::array<int,cap>;

struct Witnesses {
    unsigned sides[2]{}, seen{};
    bool one=false, separate=false;
    void add(unsigned m, int half) {
        if (!m) return;
        one |= __builtin_popcount(m)>=2;
        separate |= seen && __builtin_popcount(m|seen)>=2;
        sides[half]|=m;
        seen|=m;
    }
    void write(float* out) const {
        out[0]=one;
        out[1]=separate;
        out[2]=sides[0] && sides[1] && __builtin_popcount(sides[0]|sides[1])>=2;
    }
};

// Select an anchor on one independent half and measure it on the opposite half.
void score(const Chosen& a,int k,const int8_t* vec,const float contrast[2][dim],
           float* out,int arm) {
    float x[2][cap]{},mean[2]{};
    int order[2][cap];
    for(int h=0;h<2;++h){
        for(int i=0;i<k;++i){
            for(int d=0;d<dim;++d)x[h][i]+=contrast[h][d]*vec[int64_t(a[i])*dim+d]/127.f;
            mean[h]+=x[h][i]/k;
            order[h][i]=i;
        }
        std::stable_sort(order[h],order[h]+k,[&](int i,int j){return x[h][i]>x[h][j];});
    }
    out[3+arm]=order[0][0]==order[1][0];
    for(int h=0;h<2;++h){
        int o=1-h;
        out[5+arm]+=.5f*(x[o][order[h][0]]-mean[o]);
        if(k>=3)out[7+arm]+=.5f*(.5f*(x[o][order[h][0]]+x[o][order[h][1]])-mean[o]);
    }
}

extern "C" void run(int nfeed,int ndoc,const int64_t* qo,const int* qt,const int8_t* cc,
 const int64_t* ho,const int* hist,const int* anchors,const int8_t* cat,const int* perm,
 const int8_t* vec,const int64_t* dp,const int* dd,const int64_t* ep,const int* ed,
 const uint8_t* half,const int8_t* evt,const uint8_t* valid,const int8_t* present,
 const int8_t* state,float* all) {
 #pragma omp parallel
 {
 std::vector<int> seen(ndoc,-1),first(ndoc,-1);
 #pragma omp for schedule(dynamic,16)
 for(int f=0;f<nfeed;++f){
    for(auto p=ho[f];p<ho[f+1];++p){
        int a=hist[p]; if(a<0)continue;
        for(auto e=dp[a];e<dp[a+1];++e){
            int doc=dd[e];
            if(seen[doc]!=f){seen[doc]=f;first[doc]=a;}
            else if(first[doc]!=a)first[doc]=-2;
        }
    }
    std::vector<int> group[64];
    for(int j=0;j<128;++j){
        int a=anchors[f*128+j];
        if(a<0 || perm[a]<0)continue;
        auto& g=group[int(cat[a])];
        if(g.size()<cap && std::find(g.begin(),g.end(),a)==g.end())g.push_back(a);
    }
    for(auto row=qo[f];row<qo[f+1];++row){
        float* out=all+row*width;
        int t=qt[row]; if(t<0)continue;
        Chosen a[2];int k=0;
        for(int v:group[int(cc[row])])if(v!=t && perm[v]!=t){
            a[0][k]=v;a[1][k++]=perm[v];
        }
        out[1]=k;
        int tally[2][2]{},sum[2][2][dim]{};
        Witnesses w[2];
        auto e=ep[t],l=dp[t];
        while(l<dp[t+1] || e<ep[t+1]){
            bool is_d=e==ep[t+1] || (l<dp[t+1] && dd[l]<=ed[e]);
            bool is_e=l==dp[t+1] || (e<ep[t+1] && ed[e]<=dd[l]);
            int doc=is_d?dd[l]:ed[e],h=half[doc];
            if(is_d){
                if(seen[doc]==f && first[doc]!=t)out[0]=1;
                for(int arm=0;arm<2;++arm){
                    if(arm==0 && seen[doc]!=f)continue;
                    unsigned m=0;
                    for(int z=0;z<k;++z){
                        int v=a[arm][z];
                        if(std::binary_search(dd+dp[v],dd+dp[v+1],doc))m|=1u<<z;
                    }
                    w[arm].add(m,h);
                }
            }
            if(k>=2 && is_d!=is_e){
                auto p=is_d?evt+l*dim:state+int64_t(doc)*dim;
                if(is_d?valid[l]:present[doc]){
                    int role=is_d?0:1;
                    ++tally[h][role];
                    for(int v=0;v<dim;++v)sum[h][role][v]+=p[v];
                }
            }
            if(is_d)++l;
            if(is_e)++e;
        }
        w[0].write(out+9);w[1].write(out+12);
        int mincount=std::min({tally[0][0],tally[0][1],tally[1][0],tally[1][1]});
        out[2]=mincount;
        if(k<2 || mincount<2)continue;
        float contrast[2][dim];
        for(int h=0;h<2;++h){
            float p=tally[h][0],q=tally[h][1],s=std::sqrt(p/(p+4)*q/(q+4))/127.f;
            for(int d=0;d<dim;++d)contrast[h][d]=s*(sum[h][0][d]/p-sum[h][1][d]/q);
        }
        for(int arm=0;arm<2;++arm)score(a[arm],k,vec,contrast,out,arm);
    }
 }
 }
}
