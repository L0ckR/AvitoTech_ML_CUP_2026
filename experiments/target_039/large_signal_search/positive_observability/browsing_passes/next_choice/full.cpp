#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void integrate(int n, int nr, const int* designated, const float* sim, const int* cat,
                          const float* pct, const float* user, const float* share, const double* probability,
                          const int* alternate, const float* center, const float* scale, const float* weight,
                          double* result) {
    std::vector<float> log_weight(2*n*n);
    for (int a=0;a<n;++a) {
        for (int c=0;c<n;++c) {
            const float cos=sim[a*n+c],same=cat[a]==cat[c]?1.f:0.f;
            float raw[19]={cos,cos*cos,std::max(cos-.5f,0.f),std::max(cos-.8f,0.f),
                           same,same*cos,cos*user[c],cos*user[a],same*user[c],same*share[c]};
            float delta[5],abs_sum=0.f,square=0.f;
            for(int t=0;t<5;++t) {
                delta[t]=pct[5*c+t]-pct[5*a+t];
                raw[10+t]=std::abs(delta[t]);abs_sum+=raw[10+t];square+=delta[t]*delta[t];
            }
            raw[15]=square*.2f;raw[16]=delta[0]*delta[2];raw[17]=delta[1]*delta[3];raw[18]=cos*abs_sum*.2f;
            for(int arm=0;arm<2;++arm) {
                float val=0.f;
                for(int j=0;j<19;++j) {
                    int k=arm*19+j;
                    val+=weight[k]*std::clamp((raw[j]-center[k])/scale[k],-6.f,6.f);
                }
                log_weight[arm*n*n+a*n+c]=std::exp(val);
            }
        }
    }
    std::vector<double> null(n),w(n);
    for(int h=0;h<nr;++h) {
        int a=designated[h],replacement=alternate[a];
        double normalizer[3]={0,0,0};
        for(int c=0;c<n;++c) {
            if(c==a)continue;
            int substitute=(c==replacement?a:replacement)*n+c;
            normalizer[0]+=probability[c]*log_weight[a*n+c];
            normalizer[1]+=probability[c]*log_weight[substitute];
            normalizer[2]+=probability[c]*log_weight[n*n+substitute];
        }
        for(int c=0;c<n;++c) {
            if(c==a)continue;
            int substitute=(c==replacement?a:replacement)*n+c;
            null[c]+=probability[a]/(1.-probability[a]);
            result[c]+=probability[a]*log_weight[a*n+c]/normalizer[0];
            result[n+c]+=probability[a]*log_weight[substitute]/normalizer[1];
            result[2*n+c]+=probability[a]*log_weight[n*n+substitute]/normalizer[2];
        }
    }
    for(int k=0;k<3;++k)for(int c=0;c<n;++c)
        result[k*n+c]=std::log(result[k*n+c]/null[c]);
}
