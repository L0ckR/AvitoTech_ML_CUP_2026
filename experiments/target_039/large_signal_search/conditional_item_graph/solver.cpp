#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int K = 24;
constexpr double ridge = 20.;

extern "C" void fill(int64_t n, const int *edges, const int *lookup, int *pos, int *docs) {
    for (int64_t i=0;i<n;++i) {
        int term=lookup[edges[2*i+1]];
        if (term>=0) docs[pos[term]++]=edges[2*i];
    }
}
struct Edge { int col, co; double priority; };
extern "C" void solve(int n, int buyers, const int *target_degree, const int *self, const int *ptr,
                      const int *col,const int *ct,const int *deg,const int *gp,const int *gc,
                      const int *gv,int *output_col,float *joint,float *diagonal) {
    #pragma omp parallel for schedule(dynamic, 64)
    for(int i=0;i<n;++i) {
        std::vector<Edge> edges;
        for(int z=ptr[i];z<ptr[i+1];++z) {
            const int a=col[z];
            if(a==self[i]) continue;
            const double c=ct[z]-double(target_degree[i])*deg[a]/buyers;
            if(c>0.) edges.push_back({a,ct[z],c/std::sqrt(deg[a]+ridge)});
        }
        const int m=std::min<int>(edges.size(),K);
        std::partial_sort(edges.begin(),edges.begin()+m,edges.end(),[](const Edge& a,const Edge& b){
            return a.priority==b.priority ? a.col<b.col : a.priority>b.priority;
        });
        double l[K][K]{},v[K],w[K];
        for(int j=0;j<m;++j) {
            const int a=edges[j].col;
            for(int k=0;k<=j;++k) {
                const int b=edges[k].col;
                double c;
                if(j==k) c=deg[a]+ridge;
                else {
                    const int *found=std::lower_bound(gc+gp[a],gc+gp[a+1],b);
                    c=(found<gc+gp[a+1] && *found==b)?gv[found-gc]:0;
                }
                c-=double(deg[a])*deg[b]/buyers;
                for(int t=0;t<k;++t) c-=l[j][t]*l[k][t];
                l[j][k]=j==k?std::sqrt(c):c/l[k][k];
            }
            const double rhs=edges[j].co-double(target_degree[i])*deg[a]/buyers;
            output_col[i*K+j]=a;
            diagonal[i*K+j]=rhs/(deg[a]+ridge-double(deg[a])*deg[a]/buyers);
            double u=rhs;
            for(int t=0;t<j;++t) u-=l[j][t]*v[t];
            v[j]=u/l[j][j];
        }
        for(int j=m-1;j>=0;--j) {
            double u=v[j];
            for(int t=j+1;t<m;++t) u-=l[t][j]*w[t];
            w[j]=u/l[j][j];joint[i*K+j]=w[j];
        }
    }
}
extern "C" void score(int n, int nh, const int *ptr,const int *rows, const int *target,
                      const int *hist,const int *perm,const int *neighbors,const float *joint,
                      const float *diagonal,float *out) {
    #pragma omp parallel
    {
        std::vector<int> real(nh,-1), sham(nh,-1);
        #pragma omp for schedule(static)
        for(int i=0;i<n;++i) {
            for(int t=0;t<128;++t) {
                const int a=hist[128*i+t],b=perm[i]>=0 ? hist[128*perm[i]+t] : -1;
                if(a>=0) real[a]=i;
                if(b>=0) sham[b]=i;
            }
            for(int z=ptr[i];z<ptr[i+1];++z) {
                const int r=rows[z], j=target[r];
                if(j<0) continue;
                for(int k=0;k<K;++k) {
                    const int off=K*j+k, a=neighbors[off];
                    if(a<0) break;
                    for(int model=0;model<2;++model) {
                        if((model?sham:real)[a]!=i) continue;
                        float *d=out+6*r+3*model;
                        d[0]+=diagonal[off];d[1]+=joint[off];d[2]+=1;
                    }
                }
            }
        }
    }
}

constexpr int L=8, P=4;
static int crossing(int a,int b,const int *rp,const int *ci,const int *value) {
    const int *found=std::lower_bound(ci+rp[a],ci+rp[a+1],b);
    return found<ci+rp[a+1] && *found==b ? value[found-ci] : 0;
}
extern "C" void shortlist(int n,int buyers,const int *rp,const int *ci,const int *value,const int *deg,int *near,float *strength) {
    #pragma omp parallel for schedule(dynamic, 32)
    for(int a=0;a<n;++a) {
        std::vector<Edge> es;
        for(int q=rp[a];q<rp[a+1];++q) {
            const int b=ci[q];
            if (a==b) continue;
            const double cov=value[q]-double(deg[a])*deg[b]/buyers;
            if(cov>0) es.push_back({b,value[q],cov/std::sqrt(deg[b]+ridge)});
        }
        const int m=std::min<int>(P,es.size());
        std::partial_sort(es.begin(),es.begin()+m,es.end(),[](const Edge &x,const Edge &y) {
            return x.priority==y.priority?x.col<y.col:x.priority>y.priority;});
        for(int j=0;j<m;++j) {near[P*a+j]=es[j].col;strength[P*a+j]=es[j].priority;}
    }
}
extern "C" void suppress(int n,int users,const int *degree,const int *self,const int *rp,const int *ci,
                         const int *gp,const int *gc,const int *gv,const int *deg,const int *near,
                         const float *strength,const int *primary,const float *beta,int *sel,float *coeff) {
    #pragma omp parallel for schedule(dynamic, 32)
    for(int i=0;i<n;++i) {
        std::vector<Edge> proposals;
        int depth=0;
        for(;depth<K && primary[K*i+depth]>=0;++depth) {
            int a=primary[K*i+depth];double w=beta[K*i+depth];
            if(w<=0.) continue;
            for(int k=0;k<P;++k) {
                int b=near[P*a+k];double proxy=w*strength[P*a+k];
                if(b<0 || self[i]==b || std::binary_search(ci+rp[i],ci+rp[i+1],b)) continue;
                auto it=std::find_if(proposals.begin(),proposals.end(),[b](const Edge &e){return e.col==b;});
                if(it!=proposals.end()) it->priority+=proxy;
                else proposals.push_back({b,0,proxy});
            }
        }
        int m=std::min<int>(L,proposals.size());
        std::partial_sort(proposals.begin(),proposals.begin()+m,proposals.end(),[](const Edge& x,const Edge& y){
            return x.priority==y.priority?x.col<y.col:x.priority>y.priority;});
        double l[L][L]{},u[L],w[L];
        for(int j=0;j<m;++j) {
            int a=proposals[j].col;
            double d=-double(deg[a])*degree[i]/users;
            for(int k=0;k<depth;++k) {
                int b=primary[K*i+k];
                d-=(crossing(a,b,gp,gc,gv)-double(deg[a])*deg[b]/users)*beta[K*i+k];
            }
            for(int k=0;k<=j;++k) {
                int b=proposals[k].col;
                double c=(j==k?deg[a]+ridge:crossing(a,b,gp,gc,gv))-double(deg[a])*deg[b]/users;
                for(int z=0;z<k;++z)c-=l[j][z]*l[k][z];
                l[j][k]=j==k?std::sqrt(c):c/l[k][k];
            }
            for(int k=0;k<j;++k)d-=l[j][k]*u[k];
            u[j]=d/l[j][j];sel[K*i+j]=a;
        }
        for(int j=m-1;j>=0;--j) {
            double d=u[j];for(int k=j+1;k<m;++k)d-=l[k][j]*w[k];
            w[j]=d/l[j][j];coeff[K*i+j]=w[j];
        }
    }
}
