#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

// The same arrival-time quadrature nodes serve every archived slot of a slate.
// alpha_l x_l^rank approximates the full positional discount uniformly.
extern "C" void utility(int groups,int terms,double tau,double step,const int *off,
 const double *grid,const double *x,const double *alpha,double *u,double *pair_cost) {
 #pragma omp parallel for schedule(dynamic, 8)
 for(int g=0;g<groups;++g){
  const int start=off[g],n=off[g+1]-start;
  const double *scores=grid+start;double *h=u+start;
  std::vector<double> w(n),survive(n),mass(n),denom(n);
  for(int i=0;i<n;++i){
    w[i]=std::exp((scores[i]-scores[0])/tau);
    double cost=0;
    for(int j=0;j<n;++j)cost+=std::log1p(std::exp(scores[j]-scores[i]));
    pair_cost[start+i]=cost;
  }
  const double min_log=std::log(1e-12);
  const double max_log=std::log(40.)-std::log(w[n-1]);
  for(int k=0;min_log+k*step<=max_log+step;++k){
    const double t=std::exp(min_log+k*step);
    for(int i=0;i<n;++i){survive[i]=std::exp(-w[i]*t);mass[i]=step*w[i]*t*survive[i];}
    for(int l=0;l<terms;++l){
      double product=1.;
      for(int j=0;j<n;++j){denom[j]=x[l]+(1.-x[l])*survive[j];product*=denom[j];}
      double common=alpha[l]*product;
      if(common>1e-30)for(int i=0;i<n;++i)h[i]+=common*mass[i]/denom[i];
    }
  }
 }
}

inline double softplus(const double v){ return std::log1p(std::exp(v)); }

// Each output is the actual full-slate objective for one candidate head.
// Positive rows alone suffice for ranks, including the effect of every negative.
extern "C" void surface(int groups,int count,int mode,const int *off,const int *pptr,
 const int *positive,const int8_t *y,const double *s,const float *direction,const double *steps,
 const double *h,const double *grid,const double *pair_cost,const double *idcg,double *out) {
 #pragma omp parallel for schedule(dynamic,16)
 for(int g=0;g<groups;++g){
  const int start=off[g],n=off[g+1]-start,m=pptr[g+1]-pptr[g];const int* ps=positive+pptr[g];
  if(m==0||m==n){for(int a=0;a<count;++a)out[g*count+a]=(mode==0?1.:0.);continue;}
  std::vector<double> score(n);
  std::vector<int> rank(m);
  for(int a=0;a<count;++a){
   for(int j=0;j<n;++j)score[j]=s[start+j]+steps[a]*direction[start+j];
   double total=0.;
   for(int p=0;p<m;++p){
    const int pos=ps[p];const double v=score[pos];
    if(mode==2){
     for(int j=0;j<n;++j)if(!y[start+j])total+=softplus(score[j]-v);
    }else{
     int r=0;
     for(int j=0;j<n;++j)r+=score[j]>v || (score[j]==v && (!y[start+j]||j<pos));
     rank[p]=r;
     total+=(mode==0?h[start+r]:pair_cost[start+r]);
    }
   }
   if(mode==1)for(int p=0;p<m;++p)for(int j=0;j<m;++j)
    total-=softplus(grid[start+rank[j]]-grid[start+rank[p]]);
   out[g*count+a]=(mode==0?total/idcg[g]:-total/(m*(n-m)));
  }
 }
}

// Common proposal dictionary derives from actual choices on early complete slates.
extern "C" void proposals(int groups,const int*off,const int8_t*y,const double*b,const int*rank,
 const double*h,const double*idcg,double bandwidth,double*raw,double*local,double*adv) {
 #pragma omp parallel for schedule(dynamic,16)
 for(int g=0;g<groups;++g){
  int st=off[g],n=off[g+1]-st,m=std::accumulate(y+st,y+st+n,0);
  if(m==0||m==n)continue;
  for(int i=0;i<n;++i)if(y[st+i])for(int j=0;j<n;++j)if(!y[st+j]){
   double gap=b[st+i]-b[st+j], win=1./(1.+std::exp(gap)), kernel=std::exp(-std::abs(gap)/bandwidth);
   double ordinary=win/(m*(n-m)), near=kernel/(m*(n-m));
   int r=rank[st+i],q=rank[st+j];
   double reward=kernel*std::abs(h[st+r]-h[st+q])/(std::abs(r-q)*idcg[g]);
   raw[st+i]+=ordinary;raw[st+j]-=ordinary;
   local[st+i]+=near;local[st+j]-=near;
   adv[st+i]+=reward;adv[st+j]-=reward;
  }
 }
}
