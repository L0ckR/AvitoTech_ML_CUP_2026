#include <algorithm>
#include <cmath>

// Returns bounded-risk conditional likelihood ratios P(c|a)/q_B(c) for every a,c.
// q_B is immutable. This function never sees an anchor prior or labels.
extern "C" void conditional(int n,const float* sim,const int* cat,const float* pct,
        const float* user,const float* share,const double* q,const int* alternate,
        const float* center,const float* scale,const float* w,double* out) {
    const int nn=n*n;
    for(int a=0;a<n;++a)for(int c=0;c<n;++c) {
        float v=sim[a*n+c],m=cat[c]==cat[a]?1.f:0.f;
        float x[19]={v,v*v,std::max(v-.5f,0.f),std::max(v-.8f,0.f),m,m*v,v*user[c],v*user[a],m*user[c],m*share[c]};
        float d[5],ss=0.f,ad=0.f;
        for(int j=0;j<5;++j){d[j]=pct[5*c+j]-pct[5*a+j];x[10+j]=std::abs(d[j]);ss+=d[j]*d[j];ad+=std::abs(d[j]);}
        x[15]=ss*.2f;x[16]=d[0]*d[2];x[17]=d[1]*d[3];x[18]=v*ad*.2f;
        for(int model=0;model<2;++model) {
            float z=0.f;
            for(int j=0;j<19;++j){int k=model*19+j;z+=std::clamp((x[j]-center[k])/scale[k],-6.f,6.f)*w[k];}
            out[(model==0?0:2)*nn+a*n+c]=std::exp(z);
        }
    }
    // Preserve immutable raw scores while gathering fake-anchor rows.
    for(int a=0;a<n;++a)for(int c=0;c<n;++c) {
        int donor=(alternate[a]==c?a:alternate[a]);
        out[nn+a*n+c]=out[donor*n+c];
        out[3*nn+a*n+c]=out[2*nn+donor*n+c];
    }
    for(int k=0;k<4;++k) {
        if(k==2)continue;
        for(int a=0;a<n;++a) {
            double* row=out+k*nn+a*n;
            row[a]=0.;double total=0.;
            for(int c=0;c<n;++c) total+=q[c]*row[c];
            for(int c=0;c<n;++c) row[c]/=total;
        }
    }
}
