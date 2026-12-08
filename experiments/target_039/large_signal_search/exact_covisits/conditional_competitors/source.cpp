// Enumerate observed positive-vs-negative co-offers and test a third shared history ID.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
template<class T> vector<T> load(fs::path p) {
    auto bytes=fs::file_size(p);
    if(bytes%sizeof(T)) throw runtime_error(p.string());
    vector<T> v(bytes/sizeof(T));
    ifstream s(p,ios::binary);
    if(bytes && !s.read(reinterpret_cast<char*>(v.data()),bytes)) throw runtime_error(p.string());
    return v;
}
struct Triple { int a,b,c; };
struct Two { int a,b; };
struct Pair { int lo,hi,n=0,sign=0,nreal=0,real=0,nsham=0,sham=0; };
struct Out { float crowd=0,real=0,sham=0,crowdraw=0,realraw=0,shamraw=0; };
struct Common {int mark=-1, count=0, term[3]={-1,-1,-1};};
void add(vector<int>& counts,int i) {++counts.at(i+1);}
void cumsum(vector<int>& v){partial_sum(v.begin(),v.end(),v.begin());}
int main(int argc,char**argv) {
    if(argc!=4)throw runtime_error("source exact_root donor_risk_root work");
    fs::path exact=argv[1],exps=argv[2],out=argv[3];
    auto hist=load<Triple>(exact/"history.bin");
    auto query=load<Two>(exact/"query.bin");
    auto lengths=load<int>(exact/"length.bin");
    auto cats=load<int8_t>(out/"categories.bin");
    auto wrong=load<int>(out/"wrong.bin");
    auto donors=load<Triple>(exps/"raw.bin");
    auto visits=load<Triple>(exact/"postings.bin");
    int nd=lengths.size(), nq=wrong.size();
    int nt=0;for(auto z:visits)nt=max(nt,z.a+1);for(auto z:query)nt=max(nt,z.b+1);for(auto z:hist)nt=max(nt,z.b+1);
    vector<int> po(nt+1),no(nd+1),ho(nd+1),qo(nq+1),hh(nq+1);
    for(auto z:donors){ if(z.c>=8)add(po,z.a);else add(no,z.b); }
    for(auto z:visits)add(ho,z.b);
    for(auto z:hist)add(hh,z.a);
    for(auto z:query)add(qo,z.a);
    for(auto* v:{&po,&no,&ho,&qo,&hh})cumsum(*v);
    vector<int> pos(po.back()),neg(no.back()),viewed(ho.back());
    {
        auto pc=po,nc=no,hc=ho;
        for(auto z:donors)if(z.c>=8)pos[pc[z.a]++]=z.b;else neg[nc[z.b]++]=z.a;
        for(auto z:visits)viewed[hc[z.b]++]=z.a;
    }
    donors.clear();donors.shrink_to_fit();visits.clear();visits.shrink_to_fit();
    vector<int> row(nt,-1),hreal(nt,-1),hsham(nt,-1);
    vector<Common> shared[2];shared[0].resize(nd);shared[1].resize(nd);
    ofstream scores(out/"scores.bin",ios::binary), edges(out/"edges.bin",ios::binary),aud(out/"examples.bin",ios::binary);
    long long seen=0,other=0,recs=0;
    for(int q=0;q<nq;++q){
        int begin=qo[q],end=qo[q+1],size=end-begin;
        vector<Out> results(size);
        for(int j=begin;j<end;++j)row[query[j].b]=j;
        for(int k=hh[q];k<hh[q+1];++k)hreal[hist[k].b]=q;
        int s=wrong[q];
        for(int k=hh[s];k<hh[s+1];++k)hsham[hist[k].b]=q;
        unordered_map<uint64_t,Pair> pairs;
        for(int j=begin;j<end;++j){
            int chosen=query[j].b;
            for(int p=po[chosen];p<po[chosen+1];++p){
                int doc=pos[p];
                for(int a=no[doc];a<no[doc+1];++a){
                    int rejected=neg[a],k=row[rejected];
                    if(k<begin || k>=end || k==j || cats[k]!=cats[j])continue;
                    int lo=min(j,k),hi=max(j,k),sign=j==lo?1:-1;
                    uint64_t key=(uint64_t(lo-begin)<<32)|uint32_t(hi-begin);
                    auto& z=pairs[key];z.lo=lo;z.hi=hi;++z.n;z.sign+=sign;
                    for(int h=0;h<2;++h){
                        auto& c=shared[h][doc];
                        if(c.mark!=q){
                            c.mark=q;c.count=0;
                            auto& stamp=(h==0?hreal:hsham);
                            for(int b=ho[doc];b<ho[doc+1]&&c.count<3;++b){
                                int term=viewed[b];
                                if(stamp[term]==q)c.term[c.count++]=term;
                            }
                        }
                        int witness=-1;
                        for(int b=0;b<c.count;++b)if(c.term[b]!=chosen && c.term[b]!=rejected){witness=c.term[b];break;}
                        if(witness<0)continue;
                        if(h==0){++z.nreal;z.real+=sign;++seen;}
                        else{++z.nsham;z.sham+=sign;++other;}
                        if(h==0 && (seen<=64 || seen%401==0)){
                            int record[]={q,doc,chosen,rejected,witness};
                            aud.write(reinterpret_cast<char*>(record),sizeof(record));
                        }
                    }
                }
            }
        }
        for(auto& e:pairs){
            auto z=e.second;
            float crowd=float(z.sign)/(2+z.n),real=(z.real-z.nreal*crowd)/(2+z.nreal),sham=(z.sham-z.nsham*crowd)/(2+z.nsham);
            for(auto [idx,direction]:{make_pair(z.lo,1),make_pair(z.hi,-1)}){
                auto& a=results[idx-begin]; a.crowd+=direction*crowd;a.real+=direction*real;a.sham+=direction*sham;
                a.crowdraw++;a.realraw+=z.nreal>0;a.shamraw+=z.nsham>0;
            }
            if(z.nreal||z.nsham){
                int record[]={q,z.lo,z.hi,z.n,z.sign,z.nreal,z.real,z.nsham,z.sham};
                edges.write(reinterpret_cast<char*>(record),sizeof(record));++recs;
            }
        }
        for(auto& r:results){r.crowd=asinh(r.crowd);r.real=asinh(r.real);r.sham=asinh(r.sham);}
        scores.write(reinterpret_cast<char*>(results.data()),results.size()*sizeof(Out));
    }
    cout<<"shared positive-negative donor pairs "<<seen<<", shuffled "<<other<<", supported pairs "<<recs<<endl;
}
