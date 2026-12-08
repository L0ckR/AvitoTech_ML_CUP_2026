#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
#include <omp.h>

static uint64_t mix(uint64_t z){
 z+=0x9e3779b97f4a7c15ULL;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
 z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);
}

extern "C" void swaps(int pairs,const int *order,const int *off,const int *cell,short *chosen,uint64_t seed){
 #pragma omp parallel for schedule(static)
 for(int v=0;v<pairs;v++){
  const int a=order[2*v],b=order[2*v+1];
  int ca=cell[off[a]+chosen[a]],cb=cell[off[b]+chosen[b]];
  uint64_t r=mix(seed^v);int n[4]={},pick[4]={};
  for(int h=0;h<2;h++){
   int g=h?b:a;
   for(int j=off[g];j<off[g+1];j++)for(int q=0;q<2;q++)if(cell[j]==(q?cb:ca)){
    int t=h*2+q;++n[t];r=mix(r);if(r%n[t]==0)pick[t]=j-off[g];
   }
  }
  const int direct=n[0]*n[3],exchange=n[1]*n[2];r=mix(r);
  bool reverse=(ca!=cb)&&(int(r%(direct+exchange))>=direct);
  chosen[a]=pick[reverse?1:0];chosen[b]=pick[reverse?2:3];
 }
}

extern "C" void probabilities(int g,const int *off,const int *idx,const double *w,float *out){
 #pragma omp parallel for schedule(static)
 for(int k=0;k<g;k++){
  double total=0.;for(int j=off[k];j<off[k+1];j++)total+=w[idx[j]];
  for(int j=off[k];j<off[k+1];j++)out[j]=w[idx[j]]/total;
 }
}

// Private accumulators avoid lost updates on popular items. id 0 can be fixed
// but continues to participate in every full-slate denominator.
extern "C" void moments(int g,int dim,int independent,int has_prior,int zero_fixed,const int *off,const int *idx,
 const float*prior,const double *w,double *expected,double *variance){
 const int nt=omp_get_max_threads();
 std::vector<double> e(size_t(nt)*dim,0.),v(size_t(nt)*dim,0.);
 #pragma omp parallel
 {
  const int t=omp_get_thread_num();
  double *et=e.data()+size_t(t)*dim,*vt=v.data()+size_t(t)*dim;
  #pragma omp for schedule(static)
  for(int k=0;k<g;k++){
   double total=0.;
   if(!independent)for(int j=off[k];j<off[k+1];j++)total+=(has_prior?prior[j]:1.f)*w[idx[j]];
   for(int j=off[k];j<off[k+1];j++){
    int i=idx[j];if(zero_fixed&&!i)continue;
    double base=has_prior?prior[j]:1.,num=base*w[i];
    double p=independent?num/(1.-base+num):num/total;
    et[i]+=p;vt[i]+=p*(1.-p);
   }
  }
 }
 #pragma omp parallel for schedule(static)
 for(int j=0;j<dim;j++)for(int t=0;t<nt;t++){expected[j]+=e[size_t(t)*dim+j];variance[j]+=v[size_t(t)*dim+j];}
}

extern "C" void metrics(int groups,const int*off,const int*idx,const int*cell,const short*chosen,
 const float*prior,const double*theta,const int *degree,double*out){
 #pragma omp parallel for schedule(static)
 for(int g=0;g<groups;g++){
  int st=off[g],en=off[g+1],p=st+chosen[g],id=idx[p];
  double *a=out+size_t(g)*10;double total=0.,pval=prior[p]*std::exp(theta[id]);
  for(int j=st;j<en;j++){
   int k=idx[j];double val=prior[j]*std::exp(theta[k]);total+=val;
   if(j==p||!id||!k)continue;
   double correct=val==pval?.5:double(pval>val);
   double conly=theta[k]==theta[id]?.5:double(theta[id]>theta[k]);
   a[1]+=correct;a[2]+=conly;a[3]+=1.;
   if((cell[p]%64)==(cell[j]%64)&&std::max(degree[k],degree[id])<=2*std::min(degree[k],degree[id])&&std::abs(std::log(prior[p]/prior[j]))<=.5){
    a[4]+=correct;a[5]+=conly;a[6]+=1.;
   }
  }
  a[0]=std::log(total/pval);a[7]=id>0;
 }
}
