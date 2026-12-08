#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

// Paired Gaussian draws, counting the rank of each observed positive directly.
extern "C" void surface(int nf,int arms,const int64_t* off,const int* key,const double* scores,
                        const uint8_t* y,double sigma,int samples,double* out){
    #pragma omp parallel for schedule(dynamic,8)
    for(int f=0;f<nf;f++){
        int64_t a=off[f];int n=off[f+1]-a,k=0;std::vector<double> noisy(n),discount(n),z(n);
        for(int j=0;j<n;j++){k+=y[a+j];discount[j]=1./std::log2(2.+j);}
        if(!k){for(int arm=0;arm<arms;arm++)out[f*arms+arm]=1.;continue;}
        double idcg=0.;for(int j=0;j<k;j++)idcg+=discount[j];
        std::mt19937_64 rng(uint32_t(key[f])+5492871ULL);std::normal_distribution<double> gaussian;
        for(int sample=0;sample<samples;sample++){
            if(sample%2==0){for(auto &v:z)v=sigma*gaussian(rng);}
            for(int arm=0;arm<arms;arm++){
                for(int j=0;j<n;j++)noisy[j]=scores[(a+j)*arms+arm]+(sample%2?-1.:1.)*z[j];
                for(int j=0;j<n;j++)if(y[a+j]){
                    int above=0;for(int h=0;h<n;h++)above+=(noisy[h]>noisy[j]);out[f*arms+arm]+=discount[above]/(idcg*samples);
                }
            }
        }
    }
}
