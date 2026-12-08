#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

struct Postings {
    const int64_t* offset;
    const int32_t* doc;
};

// Index the current buyer's distinct anchors by source buyer for one query slate.
// Only an actual joint observation incurs an update of a pair count.
class Matches {
    std::vector<int> first, prev, which, changed;
public:
    explicit Matches(int n): first(n,-1) {}
    void build(const int* hist,int count,Postings index,const int* permutation) {
        for(int j=0;j<count;++j){
            int a=permutation?permutation[hist[j]]:hist[j];
            for(int64_t k=index.offset[a];k<index.offset[a+1];++k){
                int doc=index.doc[k];
                if(first[doc]<0)changed.push_back(doc);
                prev.push_back(first[doc]);which.push_back(j);first[doc]=int(prev.size())-1;
            }
        }
    }
    void count(int candidate,Postings index,int* out) const {
        if(candidate<0)return;
        for(int64_t k=index.offset[candidate];k<index.offset[candidate+1];++k)
            for(int p=first[index.doc[k]];p>=0;p=prev[p])++out[which[p]];
    }
    void reset(){for(int v:changed)first[v]=-1;changed.clear();prev.clear();which.clear();}
};

extern "C" void measure(int nfeed,int ndoc,int threads,const int64_t* qoff,const int* qid,const int64_t* hoff,const int* hid,
        const int64_t* dptr,const int* ddoc,const int64_t* eptr,const int* edoc,const int* swap,float* dest) {
    Postings d={dptr,ddoc},e={eptr,edoc};
    #pragma omp parallel num_threads(threads)
    {
        Matches dm(ndoc),em(ndoc),sh(ndoc);
        #pragma omp for schedule(dynamic,16)
        for(int q=0;q<nfeed;++q){
            int h=hoff[q+1]-hoff[q],n=qoff[q+1]-qoff[q];
            const int* hist=hid+hoff[q];
            if(h==0)continue;
            dm.build(hist,h,d,nullptr);em.build(hist,h,e,nullptr);sh.build(hist,h,e,swap);
            std::vector<int> ds(n*h),es(n*h),ss(n*h),tot(h),tsh(h);
            for(int i=0;i<n;++i){
                int c=qid[qoff[q]+i],start=i*h;
                dm.count(c,d,ds.data()+start);em.count(c,e,es.data()+start);sh.count(c,e,ss.data()+start);
                for(int j=0;j<h;++j){
                    if(c==hist[j])ds[start+j]=es[start+j]=ss[start+j]=0;
                    if(c==swap[hist[j]])ss[start+j]=0;
                    tot[j]+=es[start+j];tsh[j]+=ss[start+j];
                }
            }
            for(int i=0;i<n;++i){
                double v[12]={};
                for(int j=0;j<h;++j){
                    int k=i*h+j, da=ds[k],ex=es[k],pl=ss[k];
                    v[0]+=da;v[1]+=da>0;
                    v[2]+=ex;v[3]+=ex>0;
                    v[4]+=pl;v[5]+=pl>0;
                    if(da>0){
                        double m=(tot[j]-ex)/double(std::max(1,n-1));
                        double sham_m=(tsh[j]-pl)/double(std::max(1,n-1));
                        v[6]+=da/std::sqrt(1.+ex);v[7]+=da/std::sqrt(1.+ex/(1.+m));
                        v[8]+=da/std::sqrt(1.+pl);v[9]+=da/std::sqrt(1.+pl/(1.+sham_m));
                        v[10]+=ex>0; v[11]+=pl>0;
                    }
                }
                for(int k=0;k<12;++k)dest[(qoff[q]+i)*12+k]=std::log1p(v[k]);
            }
            dm.reset();em.reset();sh.reset();
        }
    }
}
