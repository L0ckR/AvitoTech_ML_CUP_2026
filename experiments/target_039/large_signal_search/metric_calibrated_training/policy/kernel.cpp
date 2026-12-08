#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

static uint64_t mix(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}

extern "C" void policy(int groups,int samples,double temperature,uint64_t seed,const int* off,const int* key,
                       const double *scores,const int8_t *labels,double *rewards,double *grads) {
    #pragma omp parallel for schedule(dynamic,8)
    for(int g=0;g<groups;g++) {
        int start=off[g],n=off[g+1]-start;
        const double *s=scores+start;const int8_t *y=labels+start;double *grad=grads+start;
        int m=std::accumulate(y,y+n,0);
        if(m==0||m==n){rewards[g]=1.;continue;}
        std::vector<double> w(n),t(n),unif(n),d(n),gap(n);std::vector<int> order(n),rank(n),positives;
        std::iota(order.begin(),order.end(),0);
        double maxs=*std::max_element(s,s+n),idcg=0.;
        for(int i=0;i<n;i++){
            w[i]=std::exp((s[i]-maxs)/temperature);d[i]=1./std::log2(i+2.);
            if(i<m)idcg+=d[i];if(y[i])positives.push_back(i);
        }
        for(int i=0;i+1<n;i++)gap[i]=d[i]-d[i+1];
        for(int draw=0;draw<samples;draw++){
            auto common=mix(seed^mix((uint32_t)key[g])^mix((draw/2)+0x94d049bb133111ebULL));
            for(int j=0;j<n;j++){
                if(draw%2==0)unif[j]=double((mix(common^mix(j))>>12)+.5)*0x1.0p-52;
                double u=draw%2==0?unif[j]:1.-unif[j];
                t[j]=-std::log(u)/w[j];
            }
            std::sort(order.begin(),order.end(),[&t](int a,int b){return t[a]==t[b]?a<b:t[a]<t[b];});
            for(int k=0;k<n;k++)rank[order[k]]=k;
            double reward=0.;
            for(int i:positives){
                // E[d(rank_i) | T_-i], where rank goes from 1 to n and
                // P(T_i<T_j | T_j)=1-exp(-w_i*T_j).
                double expected=d[n-1];
                for(int j=0;j<n;j++)if(j!=i){
                    int rj=rank[j]-(rank[i]<rank[j]);
                    double a=w[i]*t[j],e=std::exp(-a);
                    expected+=gap[rj]*(1.-e);
                    if(!y[j]) {
                        // Both derivatives are needed, each conditioning on
                        // a different missing coordinate.
                        int ri=rank[i]-(rank[j]<rank[i]);
                        double b=w[j]*t[i];
                        grad[i]+=gap[rj]*a*e;
                        grad[j]-=gap[ri]*b*std::exp(-b);
                    }
                }
                reward+=expected;
            }
            rewards[g]+=reward;
        }
        rewards[g]/=samples*idcg;
        const double factor=1./(samples*idcg*temperature);
        // Project away the finite-sample variation along a global score shift.
        // The true derivative sums to zero within each slate.
        double avg=std::accumulate(grad,grad+n,0.)/n;
        for(int i=0;i<n;i++)grad[i]=(grad[i]-avg)*factor;
    }
}
