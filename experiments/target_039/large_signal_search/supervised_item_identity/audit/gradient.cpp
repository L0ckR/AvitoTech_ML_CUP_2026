// Double-precision loss and derivatives for both frozen-stage objectives.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void evaluate(int64_t n, int32_t d, const int32_t* ids_p,
                         const int32_t* ids_n, const int32_t* ctx, const float* query,
                         const float* nuisance, const double* theta, const float* b,
                         const float* audience, const float* v, const int32_t* positive_count,
                         double* gp, double* gb, double* gt, double* accumulated) {
    const int width=64;
    double losses[2]={0,0};
    for(int64_t i=0;i<n;++i) {
        const int p=ids_p[i], m=ids_n[i];
        const double *coef=theta;
        const float* x=nuisance+i*d;
        double offset=double(b[p])-b[m];
        for(int j=0;j<d;++j) offset+=coef[j]*x[j];
        const double rb=1./(1.+std::exp(offset));
        losses[0]+=std::max(-offset,0.)+std::log1p(std::exp(-std::abs(offset)));
        gb[p]-=rb;gb[m]+=rb;
        for(int j=0;j<d;++j)gt[j]-=rb*x[j];
        const float *u=query+int64_t(ctx[i])*width, *ap=audience+int64_t(p)*width,
                    *an=audience+int64_t(m)*width, *vp=v+int64_t(p)*width,*vn=v+int64_t(m)*width;
        double pp[64],nn[64];
        double logit=offset;
        for(int j=0;j<width;++j) {
            pp[j]=double(u[j])-ap[j]; nn[j]=double(u[j])-an[j];
            logit+=pp[j]*vp[j]-nn[j]*vn[j];
        }
        losses[1]+=std::max(-logit,0.)+std::log1p(std::exp(-std::abs(logit)));
        const double r=1./(1.+std::exp(logit));
        if(positive_count[p]>0) {
            double* grad=gp+int64_t(p)*width;
            for(int j=0;j<width;++j)grad[j]-=r*pp[j];
        }
        if(positive_count[m]>0) {
            double* grad=gp+int64_t(m)*width;
            for(int j=0;j<width;++j)grad[j]+=r*nn[j];
        }
    }
    accumulated[0]=losses[0];accumulated[1]=losses[1];
}
