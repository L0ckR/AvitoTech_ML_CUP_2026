#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static inline float cosine(const int8_t* a,const int8_t* b,float inva,float invb) {
    int dot=0;
    #pragma omp simd reduction(+:dot)
    for(int k=0;k<128;k++) dot+=int(a[k])*int(b[k]);
    return dot*inva*invb;
}
static inline float invnorm(const int8_t* a) {
    int d=0;
    #pragma omp simd reduction(+:d)
    for(int j=0;j<128;j++) d+=int(a[j])*int(a[j]);
    return 1.f/std::sqrt(float(std::max(d,1)));
}
extern "C" void measure(int feeds,const int* off,const int* focal,const int* outrow,const int* item,const int* idx,const int8_t* cat,const int8_t* user,const int* hist,const float* anon,const int8_t* table,const double* coef,float* out) {
    #pragma omp parallel for schedule(dynamic,16) num_threads(3)
    for(int feed=0;feed<feeds;feed++) {
        int a=off[feed],b=off[feed+1],n=b-a;
        if(focal[feed]==0)continue;
        const int8_t* u=user+128*feed;float un=invnorm(u);
        float hn[6];for(int h=0;h<6;h++)hn[h]=hist[6*feed+h]>=0?invnorm(table+128LL*hist[6*feed+h]):0;
        std::vector<float> norm(n),uc(n),utility(n);
        for(int j=0;j<n;j++) {
            int r=a+j;const int v=idx[r];
            if(v>=0) {const int8_t* x=table+128LL*v;norm[j]=invnorm(x);uc[j]=cosine(u,x,un,norm[j]);}
            float lp=coef[0]+coef[6]*uc[j];for(int k=0;k<5;k++)lp+=coef[k+1]*anon[r*5+k];utility[j]=lp;
        }
        for(int j=0;j<n;j++) {
            int r=a+j;if(outrow[r]<0)continue;float* o=out+outrow[r]*24;
            o[0]=utility[j];o[1]=uc[j];float besthist=-1;
            const int8_t* x=idx[r]>=0?table+128LL*idx[r]:nullptr;
            if(x)for(int h=0;h<6;h++)if(hn[h])besthist=std::max(besthist,cosine(x,table+128LL*hist[feed*6+h],norm[j],hn[h]));
            o[2]=besthist;float nearest=-1,nearest_u=0,total_utility=0,globalmax=-20,totalcos=0;int nc=0;
            int counts[4]={0,0,0,0};float sums[4]={},maximum[4]={-20,-20,-20,-20};float upper[4]={};
            for(int k=0;k<n;k++) {
                int rr=a+k;if(k==j||item[r]==item[rr]||cat[rr]!=cat[r]||!x||idx[rr]<0)continue;
                float sim=cosine(x,table+128LL*idx[rr],norm[j],norm[k]);float util=utility[k];int g=sim>=.9?3:(sim>=.75?2:(sim>=.55?1:0));
                counts[g]++;sums[g]+=util;maximum[g]=std::max(maximum[g],util);upper[g]+=util>utility[j];
                if(sim>nearest) {nearest=sim;nearest_u=util;}
                total_utility+=util;globalmax=std::max(globalmax,util);totalcos+=sim;nc++;
            }
            o[3]=std::log1p(nc);o[4]=nc?total_utility/nc:utility[j];o[5]=nc?globalmax:utility[j];o[6]=nc?totalcos/nc:0;o[7]=nearest;
            for(int g=0;g<4;g++) {o[8+g]=std::log1p(counts[g]);o[12+g]=counts[g]?sums[g]/counts[g]:o[4];o[16+g]=counts[g]?maximum[g]:o[4];o[20+g]=upper[g]/float(std::max(1,counts[g]));}
        }
    }
}
