#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void summarize(int n, const float* sim, const int* cat, const float* pct,
                          const float* user, const float* share, const double* probability,
                          const int* rank, const int* alternate, const float* center,
                          const float* scale, const float* weight, float* result) {
    if (n < 2) return;
    std::vector<float> logits(2*n*n);
    for (int a=0;a<n;a++) for (int c=0;c<n;c++) {
        const float s=sim[a*n+c],same=(cat[a]==cat[c]);
        float raw[19]={s,s*s,std::max(s-.5f,0.f),std::max(s-.8f,0.f),same,same*s,s*user[c],s*user[a],same*user[c],same*share[c]};
        float abs_sum=0.f,square=0.f,delta[5];
        for (int j=0;j<5;j++) {
            delta[j]=pct[5*c+j]-pct[5*a+j];
            raw[10+j]=std::abs(delta[j]);abs_sum+=raw[10+j];square+=delta[j]*delta[j];
        }
        raw[15]=.2f*square;raw[16]=delta[0]*delta[2];raw[17]=delta[1]*delta[3];raw[18]=s*.2f*abs_sum;
        for (int model=0;model<2;model++){
            float val=0.f;
            for (int j=0;j<19;j++){
                int k=19*model+j;
                val+=weight[k]*std::clamp((raw[j]-center[k])/scale[k],-6.f,6.f);
            }
            logits[(model*n+a)*n+c]=val;
        }
    }
    std::vector<double> logp(n);
    for(int j=0;j<n;j++)logp[j]=std::log(probability[j]);
    for(int a=0;a<n;a++)for(int arm=0;arm<3;arm++){
        double uniform=0,sum_exp=0,z=0,w0=0,wL=0,wpL=0,maxq=0,top5=0,v2=0,uv=0,mu=0,mu2=0;
        double best[3]={-1e30,-1e30,-1e30};const int m=n-1;
        for(int c=0;c<n;c++)if(c!=a){
            const int model=(arm==1);
            const int fake=(c==alternate[a]?a:alternate[a]);
            const int from=(arm==2?fake:a);
            const double l=logits[(model*n+from)*n+c],e=std::exp(l),p=probability[c],q=p*e,x=logp[c];
            uniform+=l;v2+=l*l;mu+=x;mu2+=x*x;uv+=l*x;sum_exp+=e;
            w0+=p;z+=q;wL+=q*l;wpL+=q*x;maxq=std::max(maxq,q);
            if(rank[c]-(rank[c]>rank[a])<5)top5+=q;
            if(l>best[0]){best[2]=best[1];best[1]=best[0];best[0]=l;}
            else if(l>best[1]){best[2]=best[1];best[1]=l;}else if(l>best[2])best[2]=l;
        }
        const double ml=uniform/m,mx=mu/m,vl=std::max(0.,v2/m-ml*ml),vx=std::max(0.,mu2/m-mx*mx);
        const double kl=wL/z-std::log(z/w0),entropy=std::log(z)-(wL+wpL)/z;
        const int k=std::min(3,m);
        const double best3=(best[0]+(k>=2?best[1]:0)+(k>=3?best[2]:0))/k;
        double raw[]={ml,std::log(sum_exp/m),std::log(z/w0),best[0],best3,
            (uv/m-ml*mx)/std::max(1.e-10,std::sqrt(vl*vx)),kl,entropy/std::max(1.,std::log(double(m))),
            maxq/z,top5/z};
        for(int j=0;j<10;j++)result[(arm*n+a)*10+j]=raw[j];
    }
}
