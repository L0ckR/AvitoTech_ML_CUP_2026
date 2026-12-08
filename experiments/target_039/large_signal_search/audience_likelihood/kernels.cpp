#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

constexpr int D = 32, H = 128, W = 12;

// Histories are newest first. Do not use the event whose pre-state is requested.
static bool context(const int *item,const int *idx,int n,int first,int focal,
                    const int8_t *embed,int8_t *out) {
    float sum[D]{};
    int unique[W], count=0;
    std::fill(out,out+D,0);
    for(int j=first;j<std::min(n,first+W);++j) {
        int id=item[j];
        if(focal>0 && id==focal) return false;
        if(id<=0 || idx[j]<0 || std::find(unique,unique+count,id)!=unique+count) continue;
        auto *vec=embed+int64_t(idx[j])*D;
        bool present=false;
        for(int c=0;c<D;++c) present |= vec[c]!=0;
        if(!present) continue;
        unique[count++]=id;
        float weight=1.f/(1.f+(j-first)*.18f);
        for(int c=0;c<D;++c)sum[c]+=weight*vec[c];
    }
    float norm=0;
    for(float x:sum) norm+=x*x;
    if(count<2 || norm<1e-8) return false;
    float factor=127.f/std::sqrt(norm);
    for(int c=0;c<D;++c)out[c]=std::lround(std::clamp(sum[c]*factor,-127.f,127.f));
    return true;
}

extern "C" void snapshots(int n,const uint8_t *length,const int *ids,const int *idx,
                          const int8_t *emb,int8_t *out) {
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;++j) context(ids+j*H,idx+j*H,length[j],0,0,emb,out+j*D);
}

extern "C" int64_t build(int n,const int *docs,const uint8_t *length,const int *items,
                         const int *idx,const int8_t *emb,const int *map,int nmap,
                         const int64_t *ptr,const int *post,int8_t *edge,uint8_t *known) {
    int64_t count=0;
    #pragma omp parallel for schedule(dynamic,8) reduction(+:count)
    for(int j=0;j<n;++j) {
        int doc=docs[j];if(doc<0)continue;
        const int *ids=items+j*H,*indices=idx+j*H;
        for(int p=0;p+2<length[j];++p) {
            int id=ids[p];if(id<=0 || id>=nmap)continue;
            int term=map[id];if(term<0)continue;
            if(std::find(ids,ids+p,id)!=ids+p)continue;
            int8_t state[D];
            if(!context(ids,indices,length[j],p+1,id,emb,state))continue;
            auto it=std::lower_bound(post+ptr[term],post+ptr[term+1],doc);
            if(it==post+ptr[term+1] || *it!=doc)std::abort();
            auto k=it-post;
            std::copy(state,state+D,edge+k*D); known[k]=1;
            ++count;
        }
    }
    return count;
}

static int dot(const int8_t *x,const int8_t *y) {
    int value=0;
    for(int c=0;c<D;++c)value+=int(x[c])*y[c];
    return value;
}
struct Measure{int count[2]{}; double sum[2]{};};
static void add(Measure &a,int k,const int8_t *q,const int8_t *u) {
    if(dot(q,q)<100||dot(u,u)<100)return;
    ++a.count[k]; a.sum[k]+=std::exp((8./(127.*127.))*dot(q,u));
}
static void encode(const Measure& a,float *out) {
    for(int k=0;k<2;++k){out[k]=std::log((a.sum[k]+4)/(a.count[k]+4));out[k+2]=a.count[k];}
}

extern "C" void score(int n,const int64_t *off,const int *terms,const int *item_id,
                      const int *perm,const int8_t *qvec,const int8_t *qstate,
                      const int8_t *users,const int8_t *pre,
                      const int *recent,const int *time,int cutoff,
                      const int64_t *dp,const int *dd,const int8_t *events,const uint8_t *valid,
                      const int64_t *sp,const int *sd,float *out) {
    #pragma omp parallel for schedule(dynamic,4)
    for(int q=0;q<n;++q) {
        auto *u=qvec+q*D,*h=qstate+q*D;
        for(int64_t row=off[q];row<off[q+1];++row) {
            int t=terms[row];if(t<0)continue;
            auto z=out+row*12;
            Measure demand;
            for(auto k=dp[t];k<dp[t+1];++k) {
                int doc=dd[k];if(time[doc]>=cutoff)continue;
                add(demand,0,u,users+int64_t(doc)*D);
                if(valid[k])add(demand,1,h,events+k*D);
            }
            encode(demand,z);
            for(int arm=0;arm<2;arm++) {
                int target=arm?perm[t]:t;
                if(target<0)continue;
                Measure shown;
                for(auto k=sp[target];k<sp[target+1];++k) {
                    int doc=sd[k];if(time[doc]>=cutoff)continue;
                    add(shown,0,u,users+int64_t(doc)*D);
                    auto *hist=recent+int64_t(doc)*W;
                    if(std::find(hist,hist+W,item_id[target])==hist+W)
                        add(shown,1,h,pre+int64_t(doc)*D);
                }
                encode(shown,z+(arm+1)*4);
            }
        }
    }
}
