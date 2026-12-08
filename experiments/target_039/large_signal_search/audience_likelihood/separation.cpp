#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

constexpr int K=32;
static uint32_t hash_id(uint32_t x) {
    x ^= x>>16; x *= 0x7feb352du; x ^= x>>15; x *= 0x846ca68bu; return x^(x>>16);
}
struct Stats {
    double sum[K]{}, sq[K]{}; int n=0;
    void add(const int8_t *p) {
        ++n;
        for(int j=0;j<K;++j){double x=p[j]/127.; sum[j]+=x; sq[j]+=x*x;}
    }
};
struct Observation {const int8_t *p; int half,action;};
struct Plane {
    double dir[K]{},mid[K]{},agreement=0.,scale=0.;
};
static bool nonzero(const int8_t *p){
    return std::any_of(p,p+K,[](int8_t x){return x!=0;});
}
static void axis(const Stats &a,const Stats &s,double *w,double *mid) {
    double norm=0;
    for(int j=0;j<K;++j){
        double ma=a.sum[j]/a.n, mb=s.sum[j]/s.n;
        double var=(a.sq[j]+s.sq[j]-a.n*ma*ma-s.n*mb*mb)/std::max(a.n+s.n-2,1);
        w[j]=(ma-mb)/(1./K+std::max(var,0.)); mid[j]=.5*(ma+mb);norm+=w[j]*w[j];
    }
    if(norm>0)for(int j=0;j<K;++j)w[j]/=std::sqrt(norm);
}
static Plane fit(const Stats g[2][2]) {
    double delta[2][K],temp[K];
    Stats all[2];
    for(int h=0;h<2;++h){
        axis(g[h][1],g[h][0],delta[h],temp);
        for(int a=0;a<2;++a){
            all[a].n+=g[h][a].n;
            for(int j=0;j<K;++j){all[a].sum[j]+=g[h][a].sum[j];all[a].sq[j]+=g[h][a].sq[j];}
        }
    }
    Plane p;axis(all[1],all[0],p.dir,p.mid);
    for(int j=0;j<K;++j)p.agreement+=delta[0][j]*delta[1][j];
    double neff=2./(1./all[0].n+1./all[1].n);
    p.scale=neff/(neff+6.);
    return p;
}

extern "C" void separation(int n,const int *used,const int64_t *starts,const int *rows,const int *row_q,
                           const int8_t *qvec,const int8_t *qstate,
                           const int *uids,const int *time,int cutoff,const int8_t *users,const int8_t *pre,
                           const int64_t *dp,const int *dd,const int8_t *events,const uint8_t *valid,
                           const int64_t *sp,const int *sd,float *out) {
    #pragma omp parallel for schedule(dynamic,128)
    for(int tpos=0;tpos<n;++tpos) {
        int t=used[tpos];if(dp[t+1]-dp[t]<4||sp[t+1]-sp[t]<4)continue;
        std::vector<Observation> obs[2];
        // Remove the same buyer from both distributions before counting degrees.
        auto add=[&](int d,int a,const int8_t *y,bool ok){
            int h=hash_id(uint32_t(uids[d])^127735u)&1;
            auto *x=users+int64_t(d)*K;
            if(nonzero(x))obs[0].push_back({x,h,a});
            if(ok)obs[1].push_back({y,h,a});
        };
        int64_t i=dp[t],ie=dp[t+1],j=sp[t],je=sp[t+1];
        while(i<ie || j<je) {
            int d1=i<ie?dd[i]:INT32_MAX,d2=j<je?sd[j]:INT32_MAX;
            if(d1==d2){++i;++j;continue;}
            if(d1<d2){
                if(time[d1]<cutoff)add(d1,1,events+i*K,valid[i]);
                ++i;
            }else{
                auto *y=pre+int64_t(d2)*K;
                if(time[d2]<cutoff)add(d2,0,y,nonzero(y));
                ++j;
            }
        }
        for(int m=0;m<2;++m){
            auto &v=obs[m];
            Stats real[2][2],sham[2][2];
            std::vector<int> labels[2];
            for(auto x:v){real[x.half][x.action].add(x.p);labels[x.half].push_back(x.action);}
            if(real[0][0].n<2||real[0][1].n<2||real[1][0].n<2||real[1][1].n<2)continue;
            std::mt19937 gen(hash_id(t^90331));
            for(int h=0;h<2;h++) std::shuffle(labels[h].begin(),labels[h].end(),gen);
            int at[2]{};
            for(auto x:v)sham[x.half][labels[x.half][at[x.half]++]].add(x.p);
            Plane planes[]={fit(real),fit(sham)};
            for(auto k=starts[tpos];k<starts[tpos+1];++k){
                int r=rows[k];int q=row_q[r];
                auto *x=(m?qstate:qvec)+int64_t(q)*K;
                if(!nonzero(x))continue;
                auto *z=out+int64_t(r)*12+m*6;
                for(int arm=0;arm<2;arm++){
                    auto &p=planes[arm];
                    double margin=0.;
                    for(int a=0;a<K;++a)margin+=p.dir[a]*(x[a]/127.-p.mid[a]);
                    z[arm*3]=margin*p.scale;
                    z[arm*3+1]=p.agreement;
                    z[arm*3+2]=1.;
                }
            }
        }
    }
}
