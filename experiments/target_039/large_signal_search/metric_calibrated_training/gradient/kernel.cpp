#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

// Each column is an ascent derivative, before averaging complete feeds.
extern "C" void rows(int feeds, const int64_t* starts, const int32_t* keys,
                     const double* scores, const uint8_t* labels, double sigma,
                     int samples, int seed, double* result) {
    const double sqrt2=std::sqrt(2.), pi=std::acos(-1.);
    #pragma omp parallel for schedule(dynamic,8)
    for(int f=0;f<feeds;f++){
        const int64_t a=starts[f]; const int n=starts[f+1]-a;
        const double* b=scores+a; const uint8_t* y=labels+a; double* out=result+a*9;
        std::vector<int> pos;
        std::vector<double> discount(n+1),p(n),s1(n,0.),s2(n,0.);
        for(int j=0;j<n;j++){discount[j]=1./std::log2(2.+j);if(y[j])pos.push_back(j);}
        int k=pos.size(); if(!k)continue;
        double ideal=std::accumulate(discount.begin(),discount.begin()+k,0.);
        std::mt19937_64 labels_rng(uint32_t(keys[f])+663807ULL);
        std::shuffle(pos.begin(),pos.end(),labels_rng);
        if(k>1){for(int h=0;h<k;h++) (h<k/2?s1:s2)[pos[h]]=double(k)/(h<k/2?k/2:k-k/2);}
        double mx=*std::max_element(b,b+n),total=0.;
        for(int j=0;j<n;j++){p[j]=std::exp(b[j]-mx);total+=p[j];}
        for(int j=0;j<n;j++){double g=double(y[j])/k-p[j]/total;out[j*9]=g;out[j*9+1]=g*k/ideal;}
        if(n<=1)continue;
        std::vector<double> noisy(n*samples),sorted(n*samples),z(samples/2),original(b,b+n);
        std::sort(original.begin(),original.end());
        std::mt19937_64 rng((uint64_t(uint32_t(keys[f]))<<32)^uint32_t(seed));std::normal_distribution<double> normal(0.,1.);
        for(int h=0;h<samples;h+=2){
            for(int j=0;j<n;j++){double e=sigma*normal(rng);noisy[h*n+j]=b[j]+e;noisy[(h+1)*n+j]=b[j]-e;}
            for(int t=h;t<=h+1;t++){std::copy_n(noisy.data()+t*n,n,sorted.data()+t*n);std::sort(sorted.data()+t*n,sorted.data()+(t+1)*n);}
        }
        for(int i:pos){for(int j=0;j<n;j++){
            if(i==j||(y[j]&&j<i))continue;
            double dy=y[i]-y[j],diff=(b[i]-b[j])/(sqrt2*sigma);
            double density=std::exp(-.5*diff*diff)/(2.*std::sqrt(pi)*sigma);
            if(density<1e-16)continue;
            double mid=.5*(b[i]+b[j]);
            int rank=original.end()-std::upper_bound(original.begin(),original.end(),mid)-(b[i]>mid)-(b[j]>mid);
            double observed=discount[rank]-discount[rank+1];double smoothed=0.,half=0.;
            for(int h=0;h<samples;h+=2){
                double v=sigma/sqrt2*normal(rng);
                for(int step=0;step<2;step++){
                    int r=h+step;double pivot=mid+(step?-v:v);auto beg=sorted.data()+r*n;
                    int above=beg+n-std::upper_bound(beg,beg+n,pivot)-(noisy[r*n+i]>pivot)-(noisy[r*n+j]>pivot);
                    double gap=discount[above]-discount[above+1];smoothed+=gap;if(r<samples/2)half+=gap;
                }
            }
            smoothed/=samples;half/=(samples/2);
            const double flat=(discount[0]-discount[n-1])/(n-1);
            const double flow[]={dy*density*flat/ideal,dy*density*observed/ideal,dy*density*smoothed/ideal,
                dy*density*smoothed/k,dy*density*half/ideal,(s1[i]-s1[j])*density*smoothed/ideal,(s2[i]-s2[j])*density*smoothed/ideal};
            for(int m=0;m<7;m++){out[i*9+m+2]+=flow[m];out[j*9+m+2]-=flow[m];}
        }}
    }
}
