#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>

// exact-ID postings; a second distinct shared item is obligatory.
extern "C" void search(int nq,int ndoc,const long long* ip,const long long* hp,const int* item,const int* hist,
    const long long* term_ptr,const int* postings,const int* qu,const int* ts,const int* qblock,
    const int* du,const int* actual_u,const int* dt,const int* expiry,const int* fixed,const int* dblock,int* out) {
    std::vector<int> seen(ndoc,-1),first(ndoc,-1);
    for(int q=0;q<nq;++q){
        for(long long k=hp[q];k<hp[q+1];++k) {
            int h=hist[k];if(h<0)continue;
            for(long long p=term_ptr[h];p<term_ptr[h+1];++p) {
                int d=postings[p];
                if(dt[d]>=ts[q]||du[d]==qu[q]||actual_u[d]==qu[q])continue;
                if(seen[d]!=q){seen[d]=q;first[d]=h;}
                else if(first[d]!=h)first[d]=-2;
            }
        }
        for(long long j=ip[q];j<ip[q+1];++j) {
            int x=item[j];if(x<0)continue;
            for(long long p=term_ptr[x];p<term_ptr[x+1];++p){
                int d=postings[p];if(seen[d]!=q||first[d]==x)continue;
                bool rolling=ts[q]<=expiry[d];
                bool fixed_ok=qblock[q]==5?rolling:(qblock[q]>0&&fixed[d]&&dblock[d]==qblock[q]-1);
                if(rolling&&out[2*j+1]<0)out[2*j+1]=d;
                if(fixed_ok&&out[2*j]<0)out[2*j]=d;
                if(out[2*j]>=0&&out[2*j+1]>=0)break;
            }
        }
    }
}
