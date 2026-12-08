#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>

struct Subset {
    int n,m,M;
    std::vector<double> w,F,q;
    double mx,logz,log_observed;
    Subset(const double *s,int stride,const int8_t *y,int n_,int m_):
        n(n_),m(m_),M(m_+1),w(n),F(m==1?0:(n+1)*M),q(n) {
        mx=s[0];for(int i=1;i<n;i++)mx=std::max(mx,s[stride*i]);
        double num=0.;
        for(int i=0;i<n;i++){w[i]=std::exp(s[stride*i]-mx);if(y[i])num+=s[stride*i]-mx;}
        if(m==1) {
            double z=std::accumulate(w.begin(),w.end(),0.);logz=std::log(z);
            for(int i=0;i<n;i++)q[i]=w[i]/z;
        } else {
            F[0]=1.;
            for(int i=0;i<n;i++){
                double *cur=&F[(i+1)*M];const double *last=&F[i*M];cur[0]=1.;
                for(int k=1;k<=std::min(m,i+1);k++)cur[k]=last[k]+w[i]*last[k-1];
            }
            const double z=F[n*M+m];logz=std::log(z);
            // Unnormalized adjoints avoid reciprocal overflow when the subset is very improbable.
            std::vector<double> a(M);a[m]=1.;
            for(int i=n-1;i>=0;i--){
                double v=0.;for(int k=1;k<=std::min(m,i+1);k++)v+=a[k]*F[i*M+k-1];
                q[i]=w[i]*v/z;
                for(int k=0;k<m;k++)a[k]+=w[i]*a[k+1];
            }
        }
        log_observed=num-logz;
    }

    // Directional derivative of grad(log e_m(exp(s))) along d, equal to the
    // Hessian-vector product needed for the strictly marginal composite objective.
    void hvp(const std::vector<double>& d,double *dst,int stride) const {
        if(m==1){
            double mu=std::inner_product(d.begin(),d.end(),q.begin(),0.);
            for(int i=0;i<n;i++)dst[stride*i]=q[i]*(d[i]-mu);
            return;
        }
        std::vector<double> df((n+1)*M),a(M),da(M);
        for(int i=0;i<n;i++){
            const double wi=w[i],dw=wi*d[i];const double *last=&df[i*M],*base=&F[i*M];double *next=&df[(i+1)*M];
            for(int k=1;k<=std::min(m,i+1);k++)next[k]=last[k]+wi*last[k-1]+dw*base[k-1];
        }
        const double z=F[n*M+m],dz=df[n*M+m]/z;a[m]=1.;
        for(int i=n-1;i>=0;i--){
            const double wi=w[i],dw=wi*d[i];double v=0.;
            for(int k=1;k<=std::min(m,i+1);k++)v+=da[k]*F[i*M+k-1]+a[k]*df[i*M+k-1];
            dst[stride*i]=q[i]*(d[i]-dz)+wi*v/z;
            for(int k=0;k<m;k++){da[k]+=dw*a[k+1]+wi*da[k+1];a[k]+=wi*a[k+1];}
        }
    }
};

static double lse(const std::vector<double>& x) {
    const double top=*std::max_element(x.begin(),x.end());double d=0.;
    for(double z:x)d+=std::exp(z-top);return top+std::log(d);
}

extern "C" void objective(int ng,int K,int marginal,int gradients,const int *off,const int8_t *y,
    const int *hold,const double *score,const double *pi,double *grad,double *gate,double *metrics) {
    #pragma omp parallel for schedule(dynamic,16)
    for(int g=0;g<ng;g++){
        const int st=off[g],n=off[g+1]-st;
        const int kobs=std::accumulate(y+st,y+off[g+1],0);
        std::vector<Subset> e;e.reserve(K);std::vector<double> logjoint(K),p(n),posterior(K),mass(K);
        for(int h=0;h<K;h++){
            e.emplace_back(score+st*K+h,K,y+st,n,kobs);
            logjoint[h]=std::log(pi[g*K+h])+e[h].log_observed;
            for(int i=0;i<n;i++)p[i]+=pi[g*K+h]*e[h].q[i];
        }
        const double logmix=lse(logjoint);
        double lm=0.;for(int i=0;i<n;i++)if(y[st+i])lm-=std::log(p[i]/kobs)/kobs;
        double *met=metrics+g*6;met[0]=-logmix/kobs;met[1]=lm;
        for(int h=0;h<K;h++){
            posterior[h]=std::exp(logjoint[h]-logmix);
            if(!gradients)continue;
            double *gg=grad+st*K+h;
            if(!marginal||kobs==1){
                for(int i=0;i<n;i++)gg[i*K]=posterior[h]*(e[h].q[i]-y[st+i])/kobs;
                gate[g*K+h]=(pi[g*K+h]-posterior[h])/kobs;
            }else{
                std::vector<double> alpha(n);
                for(int i=0;i<n;i++)if(y[st+i]){
                    alpha[i]=-pi[g*K+h]/(kobs*p[i]);mass[h]+=-alpha[i]*e[h].q[i];
                }
                e[h].hvp(alpha,gg,K);gate[g*K+h]=pi[g*K+h]-mass[h];
            }
        }
        if(hold && hold[g]>=0){
            int j=hold[g];std::vector<double> cand(n);
            // Divide the complete subset probability by the held item weight to
            // condition on all revealed positives. Common factors cancel.
            for(int h=0;h<K;h++) {
                double c=posterior[h]/e[h].w[j];
                for(int i=0;i<n;i++)if(!y[st+i]||i==j)cand[i]+=c*e[h].w[i];
            }
            double den=0.,indden=0.;int rank=1,indrank=1;
            for(int i=0;i<n;i++)if(!y[st+i]||i==j){
                den+=cand[i];indden+=p[i];
                if(i!=j){rank+=cand[i]>=cand[j];indrank+=p[i]>=p[j];}
            }
            met[2]=-std::log(cand[j]/den);met[3]=-std::log(p[j]/indden);met[4]=rank;met[5]=indrank;
        }
    }
}

// Exact expected NDCG contribution E[Y_i / IDCG(m)] before any outcome is known.
// Reverse differentiate sum_m p(m|length)/IDCG(m) log e_m(w) in one pass.
extern "C" void forecast(int ng,int K,int max_m,const int *off,const int *length_group,
    const double *counts,const double *score,const double *pi,double *out) {
    #pragma omp parallel for schedule(dynamic,4)
    for(int g=0;g<ng;g++){
        const int st=off[g],n=off[g+1]-st;const double *cm=counts+length_group[g]*(max_m+1);
        int m=std::min(max_m,n);while(m>1&&cm[m]==0)m--;int M=m+1;
        for(int h=0;h<K;h++){
            std::vector<long double> w(n),f((n+1)*M),a(M);
            double mx=score[st*K+h];for(int i=1;i<n;i++)mx=std::max(mx,score[(st+i)*K+h]);
            for(int i=0;i<n;i++)w[i]=std::exp(score[(st+i)*K+h]-mx);
            f[0]=1.;
            for(int i=0;i<n;i++){
                f[(i+1)*M]=1.;for(int l=1;l<=std::min(m,i+1);l++)f[(i+1)*M+l]=f[i*M+l]+w[i]*f[i*M+l-1];
            }
            for(int l=1;l<=m;l++)if(cm[l])a[l]=cm[l]/f[n*M+l];
            for(int i=n-1;i>=0;i--){
                long double s=0.;for(int l=1;l<=std::min(m,i+1);l++)s+=a[l]*f[i*M+l-1];
                out[st+i]+=pi[g*K+h]*static_cast<double>(s*w[i]);
                for(int l=0;l<m;l++)a[l]+=w[i]*a[l+1];
            }
        }
    }
}
