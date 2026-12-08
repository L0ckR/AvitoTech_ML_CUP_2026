#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using U=uint64_t;
namespace fs=std::filesystem;

template<class T> vector<T> read(const fs::path& p){
    ifstream f(p,ios::binary|ios::ate);
    if(!f) throw runtime_error("Missing "+p.string());
    auto n=f.tellg(); vector<T> z(size_t(n)/sizeof(T)); f.seekg(0);
    f.read((char*)z.data(),n); if(!f||size_t(n)%sizeof(T))throw runtime_error("Invalid "+p.string());
    return z;
}
template<class T> void write(const fs::path&p,const vector<T>&v){
    auto temp=p;temp+=".partial";ofstream f(temp,ios::binary);f.write((const char*)v.data(),v.size()*sizeof(T));
    if(!f)throw runtime_error("Write error");f.close();fs::rename(temp,p);
}
vector<int> sorted_unique(vector<int> v){sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());return v;}
bool diversity(const int* a,int n,int needed){
    int seen[16];int size=0;
    for(int j=0;j<n;j++)if(find(seen,seen+size,a[j])==seen+size){seen[size++]=a[j];if(size>=needed)return true;}
    return false;
}
U fingerprint(const int* a,int n){
    U h=1469598103934665603ull;
    for(int j=0;j<n;j++)h=(h^uint32_t(a[j]))*1099511628211ull;
    return h;
}
vector<U> grams(const vector<int>&a,int n,int need){
    vector<U> out;
    for(int j=0;j+n<=int(a.size());j++)if(diversity(a.data()+j,n,need))out.push_back(fingerprint(a.data()+j,n));
    sort(out.begin(),out.end());out.erase(unique(out.begin(),out.end()),out.end());return out;
}
template<class T> int intersects(const vector<T>&a,const vector<T>&b,int cap=1){
    auto i=a.begin(),j=b.begin();int matches=0;
    while(i!=a.end()&&j!=b.end()){
        if(*i==*j){matches++;if(matches==cap)return cap;++i;++j;}else if(*i<*j)++i;else ++j;
    }
    return matches;
}
struct History{vector<int> seq,terms; vector<U> g8,g3;};
vector<History> load_history(const fs::path&root,const string&name){
    auto v=read<int>(root/(name+".bin"));auto ptr=read<int64_t>(root/(name+"-off.bin"));vector<History> result;
    for(size_t d=0;d+1<ptr.size();d++){
        History r;
        copy_if(v.begin()+ptr[d],v.begin()+ptr[d+1],back_inserter(r.seq),[](int x){return x>0;});
        r.terms=sorted_unique(r.seq);r.g8=grams(r.seq,8,4);r.g3=grams(r.seq,3,2);result.push_back(std::move(r));
    }return result;
}
bool short_match(const History&a,const History&b){
    if(a.seq.size()>=8||a.terms.size()<2||a.seq.size()>b.seq.size())return false;
    return search(b.seq.begin(),b.seq.end(),a.seq.begin(),a.seq.end())!=b.seq.end();
}
int risk(const History&a,const History&b){
    if(intersects(a.g8,b.g8)||short_match(a,b)||short_match(b,a))return 2;
    if(a.terms.size()<8||b.terms.size()<8||intersects(a.g3,b.g3)||intersects(a.terms,b.terms,3)>=3)return 1;
    return 0;
}
struct Union{
    vector<int> p;
    Union(int n):p(n){iota(p.begin(),p.end(),0);}
    int find(int x){return p[x]==x?x:p[x]=find(p[x]);}
    void link(int a,int b){a=find(a);b=find(b);if(a!=b)p[min(a,b)]=max(a,b);}
};
int main(int argc,char**argv){
    if(argc!=2)throw runtime_error("Expected staging directory");fs::path root=argv[1];
    auto ds=load_history(root,"dh"),qs=load_history(root,"qh");
    auto items=read<int>(root/"qi.bin"),control=read<int>(root/"qc.bin");
    auto dp=read<int>(root/"donor-time.bin"),qt=read<int>(root/"query-time.bin");auto qo=read<int64_t>(root/"qo.bin");
    if(*max_element(dp.begin(),dp.end())>=*min_element(qt.begin(),qt.end()))throw runtime_error("Temporal overlap");
    Union cluster(ds.size());unordered_map<U,int> prefix;
    for(int d=0;d<int(ds.size());d++){
        auto&v=ds[d].seq;
        if(v.size()>=16 && diversity(v.data(),16,6)){
            auto vhash=fingerprint(v.data(),16);auto [it,inserted]=prefix.emplace(vhash,d);
            if(!inserted&&equal(v.begin(),v.begin()+16,ds[it->second].seq.begin()))cluster.link(d,it->second);
        }
    }
    for(int d=0;d<int(ds.size());d++){
        auto&v=ds[d].seq;
        for(int j=1;j+16<=int(v.size());j++){
            auto it=prefix.find(fingerprint(v.data()+j,16));
            if(it!=prefix.end()&&equal(v.begin()+j,v.begin()+j+16,ds[it->second].seq.begin()))cluster.link(d,it->second);
        }
    }
    vector<int> component(ds.size());vector<vector<int>> members(ds.size());
    for(int d=0;d<int(ds.size());d++){int r=cluster.find(d);component[d]=r;members[r].push_back(d);}
    write(root/"component.bin",component);
    unordered_map<int,vector<int>> posts;
    for(int d=0;d<int(ds.size());d++)if(component[d]==d)for(int it:ds[d].terms)posts[it].push_back(d);
    vector<int> touched(ds.size(),-1),first(ds.size(),-1),risk_stamp(ds.size(),-1),risk_cache(ds.size(),-1);
    vector<unsigned char> out(items.size()*6);
    for(int q=0;q<int(qs.size());q++){
        for(int shadow=0;shadow<2;shadow++){
            int h=shadow?control[q]:q;if(h<0)continue;
            int epoch=q*2+shadow;
            for(int t:qs[h].terms){
                auto it=posts.find(t);if(it==posts.end())continue;
                for(int d:it->second){if(touched[d]!=epoch){touched[d]=epoch;first[d]=t;}else first[d]=-1;}
            }
            for(auto j=qo[q];j<qo[q+1];j++){
                auto it=posts.find(items[j]); if(it==posts.end())continue;auto k=j*6+shadow*3;
                for(int d:it->second){
                    if(touched[d]!=epoch||first[d]==items[j])continue;
                    out[k]=1;
                    if(risk_stamp[d]!=epoch){
                        int r=0;
                        for(int x:members[d]){
                            r=max(r,risk(qs[q],ds[x]));
                            if(shadow)r=max(r,risk(qs[h],ds[x]));
                            if(r==2)break;
                        }
                        risk_stamp[d]=epoch;risk_cache[d]=r;
                    }
                    if(risk_cache[d]<2)out[k+1]=1;
                    if(risk_cache[d]==0){out[k+2]=1;break;}
                }
            }
        }
    }
    write(root/"flags.bin",out);
}
