#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

static inline int dot(const int8_t* a,const int8_t* b){
    int s=0;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<128;++i)s+=int(a[i])*int(b[i]);
    return s;
}

extern "C" void calculate(int groups,int threads, const int32_t* local,const int32_t* offset,
        const uint8_t* lengths,const int8_t* users,const int32_t* hidx,const int32_t* hid,
        const int8_t* hcat,const int8_t* bank,const int32_t* idx,const int32_t* item,
        const int8_t* cat,int8_t* cosine,uint8_t* match,uint8_t* hvalid,uint8_t* cvalid,
        int8_t* cvector,float* ucos){
    #pragma omp parallel for schedule(guided,8) num_threads(threads)
    for(int g=0;g<groups;++g){
        const int feed=local[g],h=lengths[feed];
        const int8_t* u=users+int64_t(feed)*128;
        const int un=dot(u,u);
        const int8_t* history[128];
        double hn[128];
        for(int j=0;j<128;++j){
            const int64_t p=int64_t(feed)*128+j;
            history[j]=(j<h&&hidx[p]>=0)?bank+int64_t(hidx[p])*128:nullptr;
            int n=history[j]?dot(history[j],history[j]):0;
            hn[j]=n;hvalid[int64_t(g)*128+j]=(n>0);
        }
        for(int r=offset[g];r<offset[g+1];++r){
            int8_t* v=cvector+int64_t(r)*128;
            if(idx[r]>=0)std::memcpy(v,bank+int64_t(idx[r])*128,128);
            else std::memset(v,0,128);
            int cn=idx[r]>=0?dot(v,v):0;
            cvalid[r]=(cn>0);
            ucos[r]=(un&&cn)?dot(u,v)/std::sqrt(double(un)*cn):0;
            int8_t* co=cosine+int64_t(r)*128;
            uint8_t* eq=match+int64_t(r)*128;
            for(int j=0;j<h;++j){
                const int64_t p=int64_t(feed)*128+j;
                eq[j]=(cat[r]==hcat[p]) | ((item[r]>0 && item[r]==hid[p])?2:0);
                if(cn&&hn[j]>0){
                    const double cs=dot(v,history[j])/std::sqrt(cn*hn[j]);
                    co[j]=int8_t(std::max(-127.,std::min(127.,std::nearbyint(127.*cs))));
                }else co[j]=-128;
            }
            std::fill(co+h,co+128,-128);
            std::fill(eq+h,eq+128,0);
        }
    }
}
