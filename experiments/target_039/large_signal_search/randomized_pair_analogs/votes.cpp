#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void vote(int nq,int nshort,int nd,const int* ix,const float* sim,
                     const int* user,const double* yr,const double* ys,const double* prior,float* out){
    const int K=24;
    for(int row=0;row<nq;row++){
        int used[K],m=0;double w[K],p[K],r[K],s[K],sum=0,sum2=0,simw=0;
        float best=sim[row*nshort];
        for(int j=0;j<nshort&&m<K;j++){
            int k=ix[row*nshort+j];const float score=sim[row*nshort+j];
            if(k<0||k>=nd||!std::isfinite(score))continue;
            int uid=user[k];bool seen=false;for(int h=0;h<m;h++)if(used[h]==uid){seen=true;break;}
            if(seen)continue;
            used[m]=uid;w[m]=std::exp((score-best)/.105);sum+=w[m];sum2+=w[m]*w[m];simw+=w[m]*score;
            p[m]=prior[k];r[m]=yr[k];s[m]=ys[k];m++;
        }
        float* result=out+row*6;result[2]=m;
        if(m<8)continue;
        double n=sum*sum/sum2,pr=0,real=0,sham=0;
        for(int j=0;j<m;j++){pr+=w[j]*p[j]/sum;real+=w[j]*r[j]/sum;sham+=w[j]*s[j]/sum;}
        auto diff=[&](double m){double f=(n*m+16*pr)/(n+16);return std::log(f/(1-f))-std::log(pr/(1-pr));};
        result[0]=std::clamp(diff(real),-1.5,1.5);result[1]=std::clamp(diff(sham),-1.5,1.5);
        result[3]=n;result[4]=best;result[5]=simw/sum;
    }
}
