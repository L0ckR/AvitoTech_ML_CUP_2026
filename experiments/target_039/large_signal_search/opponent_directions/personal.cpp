#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static int dot8(const int8_t* a,const int8_t* b) {
    int sum=0;
    for(int i=0;i<128;++i) sum+=a[i]*b[i];
    return sum;
}

// Store only the compact selected J rows, including zero rows for missing current competitors.
extern "C" void current(
    int rows,const int* row,const int* group,const int* off,const int* order,const int* id,
    const int8_t* cat,const int8_t* vec,const float* inv,float* q,int* number) {
    for(int u=0;u<rows;++u) {
        int j=row[u],g=group[u],count=0;
        if(!inv[j] || cat[j]<0) continue;
        const int8_t* vj=vec+128LL*j;
        float* d=q+128LL*u;
        for(int s=off[g];s<off[g+1] && count<4;++s) {
            int k=order[s];
            if(cat[k]!=cat[j] || id[k]==id[j] || !inv[k]) continue;
            const int8_t* vk=vec+128LL*k;
            if(dot8(vj,vk)*inv[j]*inv[k]<.55f) continue;
            ++count;
            for(int h=0;h<128;++h) d[h]+=vk[h]*inv[k]-vj[h]*inv[j];
        }
        if(!count) continue;
        number[u]=count;
        for(int h=0;h<128;++h) d[h]/=count;
    }
}

// Per-exact-J covariance of buyer similarity and competitor contrast, with identical supports.
extern "C" void evaluate(
    int rows,const int* node,const int* who,const float* q,const int8_t* buyer,const float* invbuyer,
    const int* off,const int* srcdoc,const int* shdoc,const float* delta,const int8_t* srcbuyer,
    const float* invsrc,float* out) {
    std::vector<double> geom,sim,placebo;
    for(int r=0;r<rows;++r) {
        int j=node[r],u=who[r];
        if(j<0 || !invbuyer[u]) continue;
        const int8_t* uq=buyer+128LL*u;
        int n=off[j+1]-off[j];
        geom.resize(n);sim.resize(n);placebo.resize(n);
        double mean=0;
        for(int v=0;v<n;++v) {
            int e=v+off[j],a=srcdoc[e],b=shdoc[e];
            sim[v]=dot8(uq,srcbuyer+128LL*a)*double(invbuyer[u])*invsrc[a];
            placebo[v]=dot8(uq,srcbuyer+128LL*b)*double(invbuyer[u])*invsrc[b];
            const float* qa=q+128LL*r;
            const float* d=delta+128LL*e;
            float s=0;
            for(int h=0;h<128;++h) s+=qa[h]*d[h];
            geom[v]=s; mean+=s;
        }
        mean/=n;
        double true_value=0,sham_value=0;
        for(int v=0;v<n;++v) {
            true_value+=(geom[v]-mean)*sim[v];
            sham_value+=(geom[v]-mean)*placebo[v];
        }
        out[2*r]=true_value/(n+3);
        out[2*r+1]=sham_value/(n+3);
    }
}
