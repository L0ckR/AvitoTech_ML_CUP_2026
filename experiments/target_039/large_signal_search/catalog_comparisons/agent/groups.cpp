#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

constexpr int channels=10;
static int root(int* parent,int row){
    while(parent[row]!=row){parent[row]=parent[parent[row]];row=parent[row];} return row;
}
extern "C" void groups(int nf,const int* off,const int8_t* cat,const int* rawid,
         const int8_t* vec,const float* features,int* out,long long* counts){
 #pragma omp parallel for schedule(dynamic,16)
 for(int f=0;f<nf;++f){
    int a=off[f],n=off[f+1]-a;
    std::vector<int> parent(n*channels),norm(n);
    for(int i=0;i<n;++i){
        for(int s=0;s<channels;++s)parent[s*n+i]=i;
        auto p=vec+int64_t(a+i)*128;for(int h=0;h<128;++h)norm[i]+=int(p[h])*p[h];
    }
    auto connect=[&](int s,int i,int j){
        ++counts[int64_t(f)*channels+s];
        int* p=parent.data()+s*n;int v=root(p,i),u=root(p,j);
        if(v!=u)p[std::max(v,u)]=std::min(v,u);
    };
    for(int i=0;i<n;++i)for(int j=0;j<i;++j){
        if(rawid[a+i]==rawid[a+j] || cat[a+i]!=cat[a+j] || !norm[i] || !norm[j])continue;
        const auto* u=vec+int64_t(a+i)*128;const auto* v=vec+int64_t(a+j)*128;
        int dot=0;for(int h=0;h<128;++h)dot+=int(u[h])*v[h];
        if(dot<=0)continue;
        double cos=dot/std::sqrt(double(norm[i])*norm[j]);
        if(cos<.85)continue;
        connect(0,i,j);
        if(cos<.90)continue;
        connect(1,i,j);
        if(cos<.95)continue;
        connect(2,i,j);
        if(cos>=.97)connect(3,i,j);
        if(cos>=.985)connect(4,i,j);
        if(cos>=.995)connect(5,i,j);
        if(!std::memcmp(u,v,128))connect(6,i,j);
        const auto* x=features+int64_t(a+i)*5;const auto* y=features+int64_t(a+j)*5;
        if(x[1]==y[1])connect(7,i,j);
        if(x[0]==y[0] && x[1]==y[1] && x[2]==y[2])connect(8,i,j);
        if(!std::memcmp(x,y,sizeof(float)*5))connect(9,i,j);
    }
    for(int i=0;i<n;++i)for(int s=0;s<channels;++s)out[int64_t(a+i)*channels+s]=a+root(parent.data()+s*n,i);
 }
}
