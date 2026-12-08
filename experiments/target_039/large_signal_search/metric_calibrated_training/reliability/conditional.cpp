#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

// Partition and inclusion marginals of independent Bernoullis conditioned on
// the observed cardinality. The common intercept cancels from this distribution.
extern "C" void conditional(int nf,const int* off,const double* logits,const uint8_t* y,
        double* loss,double* inclusion,int draws,int dim,const float* features,float* sampled){
 #pragma omp parallel for schedule(dynamic,16)
 for(int f=0;f<nf;++f){
    int beg=off[f],len=off[f+1]-beg,k=0;
    double mean=0;
    for(int i=0;i<len;++i){k+=y[beg+i];mean+=logits[beg+i]/len;}
    loss[f]=0.;
    if(k==0 || k==len){
        for(int i=0;i<len;++i)inclusion[beg+i]=double(k==len);
        if(draws && k==len){
            for(int j=0;j<draws;++j)for(int d=0;d<dim;++d){
                double total=0;for(int i=0;i<len;++i)total+=features[int64_t(beg+i)*dim+d];
                sampled[(int64_t(f)*draws+j)*dim+d]=total;
            }
        }
        continue;
    }
    double c=std::log(double(k)/(len-k))-mean;
    std::vector<double> yes(len),no(len),table((len+1)*(k+1));
    table[0]=1;
    for(int i=0;i<len;++i){
        double s=logits[beg+i]+c, e=std::exp(-std::abs(s));
        yes[i]=(s>=0?1.:e)/(1.+e);no[i]=(s>=0?e:1.)/(1.+e);
        loss[f]+=std::log1p(e)+(y[beg+i]?std::max(-s,0.):std::max(s,0.));
        auto p=table.data()+i*(k+1),q=p+k+1;
        q[0]=no[i]*p[0];
        for(int j=1;j<=std::min(k,i+1);++j)q[j]=no[i]*p[j]+yes[i]*p[j-1];
    }
    double norm=table[len*(k+1)+k];loss[f]+=std::log(norm);
    std::vector<double> adj(k+1);adj[k]=1;
    for(int i=len-1;i>=0;--i){
        double v=0.;auto p=table.data()+i*(k+1);
        for(int j=1;j<=std::min(k,i+1);++j)v+=adj[j]*p[j-1];
        inclusion[beg+i]=yes[i]*v/norm;
        for(int j=0;j<k;++j)adj[j]=no[i]*adj[j]+yes[i]*adj[j+1];
        adj[k]*=no[i];
    }
    if(!draws)continue;
    std::mt19937_64 gen(938103+uint64_t(f)*187049);
    std::uniform_real_distribution<double> uniform(0.,1.);
    for(int j=0;j<draws;++j){
        auto dest=sampled+(int64_t(f)*draws+j)*dim;
        int left=k;
        for(int i=len-1;i>=0 && left;--i){
            auto p=table.data()+i*(k+1);
            double prob=yes[i]*p[left-1]/p[k+1+left];
            if(i+1==left || uniform(gen)<prob){
                auto row=features+int64_t(beg+i)*dim;
                for(int d=0;d<dim;++d)dest[d]+=row[d];
                --left;
            }
        }
    }
 }
}
