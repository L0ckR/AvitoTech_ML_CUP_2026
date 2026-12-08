#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

constexpr int D=128, P=32, K=12, generic=33, rel=14;
static uint64_t hash64(uint64_t v){v+=0x9e3779b97f4a7c15ULL;v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;return v^(v>>31);}
static float dot(const int8_t*a,const int8_t*b){int d=0;for(int j=0;j<D;++j)d+=int(a[j])*b[j];return float(d);}
static float cosine(const int8_t*a,const int8_t*b){return dot(a,b)/std::sqrt(std::max(1.f,dot(a,a)*dot(b,b)));}

// Pair extraction never sees outcomes. On held source pick one uniform unordered
// pair per donor, optionally requiring geometry around both; on val enumerate all.
extern "C" int edges(int nf,const int* off,const int* iid,const int* idx,const int8_t* cat,
 const int16_t* pos,const uint8_t* use,const int8_t* vec,int limit,int capacity,int* out){
 int n=0;
 for(int f=0;f<nf;++f)if(use[f]){
    uint64_t best=UINT64_MAX;int a0=-1,b0=-1;
    for(int a=off[f];a<off[f+1];++a)if(idx[a]>=0)for(int b=a+1;b<off[f+1];++b){
        if(idx[b]<0 || cat[a]!=cat[b] || iid[a]==iid[b] || (limit && std::abs(int(pos[a])-pos[b])>12))continue;
        auto x=vec+int64_t(idx[a])*D,y=vec+int64_t(idx[b])*D;
        int xy=int(dot(x,y));if(xy<=0)continue;
        if(double(xy)/std::sqrt(double(dot(x,x))*dot(y,y))<.95)continue;
        int u=iid[a]<iid[b]?a:b,v=iid[a]<iid[b]?b:a;
        if(limit){
            uint64_t h=hash64((uint64_t(iid[u])<<32)|uint32_t(iid[v]));
            if(h<best){best=h;a0=u;b0=v;}
        }else{if(n<capacity){out[n*3]=f;out[n*3+1]=u;out[n*3+2]=v;}++n;}
    }
    if(limit && a0>=0){if(n<capacity){out[n*3]=f;out[n*3+1]=a0;out[n*3+2]=b0;}++n;}
 }
 return n;
}

extern "C" void build(int n,const int* pairs,const int* ids,const int* idx,const int8_t* cat,
 const float* raw,const uint16_t* rank,const int* off,const int* uid,const int8_t* user,
 const int* hid,const int* hidx,const int8_t* hc,const uint8_t* hlen,const int8_t* vec,
 const int8_t* pcs,float* common,float* real,float* sham,float* check){
 #pragma omp parallel for schedule(dynamic,64)
 for(int p=0;p<n;++p){
    int f=pairs[3*p],a=pairs[3*p+1],b=pairs[3*p+2],len=off[f+1]-off[f];
    const auto va=vec+int64_t(idx[a])*D,vb=vec+int64_t(idx[b])*D;
    float ca[K],cb[K],rec[K];uint64_t salt[K];int seen[K];int k=0;
    for(int j=0;j<hlen[f] && k<K;++j){
        int h=f*128+j,q=hidx[h],id=hid[h];
        if(q<0 || id<=0 || hc[h]!=cat[a] || std::find(seen,seen+k,id)!=seen+k)continue;
        auto vv=vec+int64_t(q)*D;if(!dot(vv,vv))continue;
        ca[k]=cosine(va,vv);cb[k]=cosine(vb,vv);rec[k]=1.f/(1.f+j/16.f);
        seen[k]=id;salt[k]=hash64((uint64_t(uint32_t(uid[f]))<<32)^uint32_t(id)^562033ULL);++k;
    }
    auto g=common+int64_t(p)*generic;int z=0;
    for(int part=0;part<4;++part)for(int j=0;j<5;++j){
        double u=part%2==0?raw[a*5+j]:rank[a*5+j]/(2.*len);
        double v=part%2==0?raw[b*5+j]:rank[b*5+j]/(2.*len);
        if(!std::isfinite(u))u=.5;if(!std::isfinite(v))v=.5;
        g[z++]=part<2?u-v:(u-.5)*(u-.5)-(v-.5)*(v-.5);
    }
    for(int j=0;j<8;++j)g[z++]=(pcs[int64_t(idx[a])*P+j]-pcs[int64_t(idx[b])*P+j])/127.f;
    const auto u=user+int64_t(f)*D;
    g[z++]=cosine(u,va)-cosine(u,vb);
    if(k){
        float sa=0,sb=0,wa=0,wb=0,sw=0;
        for(int j=0;j<k;++j){sa+=ca[j];sb+=cb[j];wa+=rec[j]*ca[j];wb+=rec[j]*cb[j];sw+=rec[j];}
        g[z]=(sa-sb)/k;g[z+1]=*std::max_element(ca,ca+k)-*std::max_element(cb,cb+k);
        g[z+2]=(wa-wb)/sw;g[z+3]=ca[0]-cb[0];
    }
    check[2*p]=k;
    if(k<2)continue;
    std::array<int,K> cycle;for(int j=0;j<k;++j)cycle[j]=j;
    std::sort(cycle.begin(),cycle.begin()+k,[&](int i,int j){return salt[i]<salt[j];});
    int rot[K];for(int j=0;j<k;++j)rot[cycle[j]]=cycle[(j+1)%k];
    float w[K],tot=0;
    for(int j=0;j<k;++j){w[j]=std::exp(12.f*(std::min(ca[j],cb[j])-1.f))*std::sqrt(rec[j]);tot+=w[j];}
    auto kstar=std::max_element(w,w+k)-w;check[2*p+1]=kstar!=std::max_element(ca,ca+k)-ca || kstar!=std::max_element(cb,cb+k)-cb;
    for(int alt=0;alt<2;++alt){
        auto h=(alt?sham:real)+int64_t(p)*rel;
        float contrast=0,confidence=0,plain=0,cplain=0;
        for(int j=0;j<k;++j){
            int v=alt?rot[j]:j;
            float d=ca[v]-cb[v],aff=std::min(ca[v],cb[v]);
            contrast+=w[j]/tot*d;confidence+=w[j]/tot*aff;plain+=d/k;cplain+=aff/k;
        }
        h[0]=contrast-plain;
        int top=alt?rot[kstar]:kstar;h[1]=ca[top]-cb[top]-plain;
        // The conditional gain in joint fit over the average historical listing
        // modulates five raw gaps, five percentile gaps and the buyer-dot gap.
        for(int j=0;j<10;++j)h[2+j]=g[j]*(confidence-cplain);
        h[12]=g[28]*(confidence-cplain);
        h[13]=(contrast-plain)*std::sqrt(float(k)/K);
    }
 }
}
