#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int D=22;
using V=std::array<float,D>;

static inline void add(const float* a,const float* c,bool same,const float* scale,V& row,V* col) {
    float dx[5],sq=0;
    int positive=0,negative=0;
    for(int j=0;j<5;++j){
        dx[j]=(c[j]-a[j])/scale[j];sq+=dx[j]*dx[j];
        positive+=dx[j]>1e-6;negative+=dx[j]<-1e-6;
    }
    const float k=1.f/(1.f+sq*.2f);
    float out[11]={k,k*k,0,0,0,0,0,k*(positive>0 && !negative),k*(negative>0 && !positive),k*(positive>=4),k*(negative>=4)};
    for(int j=0;j<5;++j)out[j+2]=k*dx[j]/(1+std::abs(dx[j]));
    for(int j=0;j<11;++j){
        row[j]+=out[j]; if(same)row[11+j]+=out[j];
        if(col){(*col)[j]+=out[j];if(same)(*col)[11+j]+=out[j];}
    }
}

// Two candidates [first chosen, second skipped] on each original or substituted whole menu.
extern "C" void focal(int n,const int* group,const int* off,const int* item,const uint8_t* cat,const float* x,
                      const int* focus,const uint8_t* fcat,const float* fx,const float* scale,float* out) {
    for(int r=0;r<n;++r){
        const int g=group[r];V a{},b{};int hits=0;
        for(int j=off[g];j<off[g+1];++j){
            if(item[j]==focus[r*2]||item[j]==focus[r*2+1])continue;
            ++hits;
            add(fx+r*10,x+j*5,cat[j]==fcat[r*2],scale,a,nullptr);
            add(fx+r*10+5,x+j*5,cat[j]==fcat[r*2+1],scale,b,nullptr);
        }
        for(int z=0;z<D;++z){
            out[(r*2)*D+z]=a[z]/std::max(hits,1);
            out[(r*2+1)*D+z]=b[z]/std::max(hits,1);
        }
    }
}

extern "C" void slate(int n,const int* offset,const int* ids,const uint8_t* cat,const float* feat,const float* scale,
                     const int* sg,const int* so,const int* sid,const uint8_t* scat,const float* sx,float* out,float* sham) {
    for(int g=0;g<n;++g){
        int a=offset[g],b=offset[g+1],s=b-a;
        if(s<3)continue;
        std::vector<V> rows(s),cols(s),other(s);
        V total{},foreign_mean{};
        for(int i=a;i<b;++i)for(int j=a;j<b;++j)if(i!=j)
            add(feat+i*5,feat+j*5,cat[i]==cat[j],scale,rows[i-a],&cols[j-a]);
        for(auto& r:rows)for(int z=0;z<D;++z)total[z]+=r[z];
        int h=sg[g],count=0;
        // A donor candidate whose ID is already in the target menu is excluded for every competitor.
        for(int j=so[h];j<so[h+1];++j){
            if(std::find(ids+a,ids+b,sid[j])!=ids+b)continue;
            ++count;
            for(int i=a;i<b;++i)add(feat+i*5,sx+j*5,cat[i]==scat[j],scale,other[i-a],nullptr);
        }
        for(auto& r:other)for(int z=0;z<D;++z)foreign_mean[z]+=r[z]/s;
        for(int i=a;i<b;++i)for(int z=0;z<D;++z){
            out[i*D+z]=((s-1)*rows[i-a][z]+cols[i-a][z]-total[z])/float((s-1)*(s-2));
            sham[i*D+z]=s/float(s-1)*(other[i-a][z]-foreign_mean[z])/std::max(1,count);
        }
    }
}
