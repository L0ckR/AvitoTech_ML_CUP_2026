// Bayesian filtering over the competing listings in a single impression.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr int width = 128;
constexpr int horizons = 3;
constexpr int features = 8; // two emission functions, bag and three horizons each
constexpr int replicas = 4; // real order plus three common within-user permutations
constexpr double hazard[horizons] = {0.5, 0.125, 0.03125};
}

extern "C" void slate_filter(int groups, const int64_t* offset, const int64_t* feeds,
                             const int32_t* length, const int8_t* similarity,
                             const uint8_t* match, float* out) {
    #pragma omp parallel for schedule(dynamic, 128)
    for (int g = 0; g < groups; ++g) {
        const int n = static_cast<int>(offset[g+1] - offset[g]);
        const int h = length[g];
        const int64_t first = offset[g];
        std::array<std::array<int, width>, replicas> order;
        for (int k=0; k<replicas; ++k) {
            std::iota(order[k].begin(), order[k].end(), 0);
            if (k) {
                uint64_t key = static_cast<uint64_t>(feeds[g]);
                std::seed_seq seed{uint32_t(key),uint32_t(key >> 32),uint32_t(52013 + k)};
                std::mt19937 gen(seed);
                std::shuffle(order[k].begin(), order[k].begin()+h, gen);
            }
        }
        std::vector<double> lik(n*h), bag(n), post(n*horizons);
        for (int em=0; em<2; ++em) {
            std::fill(bag.begin(), bag.end(), 0.);
            for (int t=0; t<h; ++t) {
                double sum=0., normalizer=0.;
                int valid=0;
                for (int i=0; i<n; ++i) {
                    int q=similarity[(first+i)*width+t];
                    if(q!=-128) { sum+=q; ++valid; }
                }
                double missing=valid ? sum/valid : 0.;
                for (int i=0; i<n; ++i) {
                    const int64_t ix=(first+i)*width+t;
                    int q=similarity[ix];
                    double observed=(q==-128 ? missing : q)/127.;
                    double l=std::exp(5.*observed);
                    if(em && (match[ix]&1)) l*=3.;
                    lik[t*n+i]=l;
                    normalizer+=l;
                }
                for (int i=0; i<n; ++i) {
                    lik[t*n+i]*=n/normalizer;
                    bag[i]+=lik[t*n+i];
                }
            }
            for(int i=0;i<n;++i) {
                const auto row=(first+i)*2*features;
                out[row+em*4]=out[row+features+em*4]=h ? std::log(bag[i]/h) : 0.;
            }
            for(int k=0;k<replicas;++k) {
                std::fill(post.begin(),post.end(),1.);
                for(int step=h-1;step>=0;--step) {
                    const double* l=lik.data()+order[k][step]*n;
                    for(int j=0;j<horizons;++j) {
                        double* p=post.data()+j*n;
                        double z=0.;
                        for(int i=0;i<n;++i) {
                            p[i]=l[i]*((1.-hazard[j])*p[i]+hazard[j]);
                            z+=p[i];
                        }
                        const double norm=n/z;
                        for(int i=0;i<n;++i) p[i]*=norm;
                    }
                }
                for(int j=0;j<horizons;++j) for(int i=0;i<n;++i) {
                    const auto ix=(first+i)*2*features+em*4+1+j;
                    const double lp=std::log(post[j*n+i]);
                    if(!k) out[ix]=lp;
                    else out[ix+features]+=lp/(replicas-1);
                }
            }
        }
    }
}
