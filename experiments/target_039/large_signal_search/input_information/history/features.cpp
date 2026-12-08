#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int L=256,D=128,W=18;
static uint64_t hash64(uint64_t v){v+=0x9e3779b97f4a7c15ULL;v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;return v^(v>>31);}
struct Bridge{int target,sham;float weight;bool switched;};

extern "C" void score(int nf,const int* off,const int* cidx,const int8_t* ccat,const int* feed,
 const int* len,const int* ids,const int* hx,const int8_t* cat,const int8_t* type,
 const int8_t* src,const int8_t* emb,const int8_t* joint,const float* norm,float* out,int* info){
 #pragma omp parallel for schedule(dynamic,8)
 for(int f=0;f<nf;++f){
    const int O=f*L,N=len[f];std::vector<int> known[64],missing[64];
    int perm[L];uint64_t keys[L];
    for(int j=0;j<N;++j){
        int q=hx[O+j],c=cat[O+j];perm[j]=j;
        if(q>=0 && norm[q]>0){
            auto& group=known[c];bool dup=false;
            for(int z:group)if(ids[O+j]==ids[O+z]){dup=true;break;}
            if(!dup){group.push_back(j);keys[j]=hash64((uint64_t(feed[f])<<32)^uint32_t(ids[O+j])^44639ULL);}
        }else missing[c].push_back(j);
    }
    int n_permuted=0,matchcount=0,mixedcount=0;
    for(auto& group:known){
        std::vector<int> pool=group;
        auto cell=[&](int j){return (int(type[O+j])*128+src[O+j])*3+(j>=32)+(j>=96);};
        std::sort(pool.begin(),pool.end(),[&](int a,int b){return cell(a)==cell(b)?keys[a]<keys[b]:cell(a)<cell(b);});
        for(int a=0,b;a<int(pool.size());a=b){
            b=a+1;while(b<int(pool.size()) && cell(pool[a])==cell(pool[b]))++b;
            int shift=(b-a)/2;
            for(int k=a;k<b;++k){int u=pool[k],v=pool[a+(k-a+shift)%(b-a)];perm[u]=v;
                if(joint[hx[O+u]]!=joint[hx[O+v]])++n_permuted;}
        }
    }
    std::vector<Bridge> links[64];int true_returns=0;
    for(int c=0;c<64;++c){
        const auto& miss=missing[c];
        for(int ti=0;ti<int(miss.size());++ti){
            int t=miss[ti];if(t>=64)break;
            bool earlier=false;for(int k=0;k<ti;++k)if(ids[O+miss[k]]==ids[O+t])earlier=true;
            if(earlier)continue;
            int p=-1;for(int k=ti+1;k<int(miss.size());++k){int v=miss[k];if(v>=t+4 && ids[O+v]==ids[O+t]){p=v;break;}}
            if(p<0)continue;++true_returns;
            auto context=[&](int j){
                for(int e=j+1;e<std::min(j+9,N);++e){
                    int q=hx[O+e];if(cat[O+e]==c && q>=0 && norm[q]>0)return e;
                }return -1;
            };
            int a=context(p);if(a<0)continue;
            int best=-1,sb=-1;uint64_t priority=UINT64_MAX;
            for(int k=ti+1;k<int(miss.size());++k){
                int q=miss[k];if(q<t+4 || ids[O+q]==ids[O+t] || type[O+p]!=type[O+q] || src[O+p]!=src[O+q])continue;
                if(((p>=32)+(p>=96)) != ((q>=32)+(q>=96)))continue;
                int z=context(q);if(z<0 || ids[O+a]==ids[O+z])continue;
                uint64_t h=hash64((uint64_t(feed[f])<<32)^uint32_t(q+257*p));
                if(h<priority){priority=h;best=q;sb=z;}
            }
            if(best<0)continue;
            links[c].push_back({a,sb,float(std::exp2(-t/32.)),type[O+t]!=type[O+p]});
            ++matchcount;
        }
    }
    for(int n=off[f];n<off[f+1];++n){
        float* s=out+int64_t(n)*W;int q=cidx[n],c=ccat[n];auto& g=known[c];
        if(q<0 || norm[q]<=0 || g.size()<1)continue;
        const auto* candidate=emb+int64_t(q)*D;
        float sim[L]{},maxcos=-2,mu=0;
        auto getcos=[&](int j){int r=hx[O+j],dot=0;const auto* v=emb+int64_t(r)*D;
            for(int b=0;b<D;++b)dot+=int(candidate[b])*v[b];return dot/(norm[q]*norm[r]);};
        for(int j:g){sim[j]=getcos(j);maxcos=std::max(maxcos,sim[j]);mu+=sim[j]/g.size();}
        int qc=joint[q],env=qc%9,amp=qc/9;
        for(int arm=0;arm<2;++arm)for(int pool=0;pool<2;++pool){
            int recent=g.front(),count=0,freq[27]{};
            double mass=0,hist[27]{};
            for(int j:g)if(!pool || type[O+j]==type[O+recent]){
                int lab=joint[hx[O+(arm?perm[j]:j)]];
                double w=std::exp(8.*(sim[j]-maxcos))*std::exp2(-j/64.);
                ++count;++freq[lab];mass+=w;hist[lab]+=w;
            }
            if(count<2)continue;
            int nE=0,nA=0,nL=0,nH=0;double wE=0,wA=0,wL=0,wH=0;
            for(int j=0;j<27;++j){
                hist[j]*=count/mass;
                if(j%9==env){nE+=freq[j];wE+=hist[j];}
                if(j/9==amp){nA+=freq[j];wA+=hist[j];}
                if(j/9==0){nL+=freq[j];wL+=hist[j];}
                if(j/9==2){nH+=freq[j];wH+=hist[j];}
            }
            double lpE=std::log((wE+1)/(nE+1)),lpA=std::log((wA+1)/(nA+1));
            if(!arm)s[pool]=lpE;
            auto z=s+2+arm*5;
            if(!pool){z[0]=lpA;z[1]=std::log((hist[qc]+1)/(freq[qc]+1))-std::log((wE+3)/(nE+3));}
            else{
                z[2]=lpA;
                if(nL>=2 && nH>=2){
                    z[3]=lpA;z[4]=(amp-1)*(std::log((wH+1)/(wL+1))-std::log(double(nH+1)/(nL+1)));
                    if(!arm)++mixedcount;
                }
            }
        }
        if(!links[c].empty()){
            float total=0,sw=0;float mx[2]{-2,-2};
            for(auto e:links[c]){
                total+=e.weight;if(e.switched)sw+=e.weight;
                float a=getcos(e.target),d=getcos(e.sham);
                for(int arm=0;arm<2;++arm){const float v=arm?d:a;auto dest=s+12+3*arm;
                    dest[0]+=e.weight*(v-mu);mx[arm]=std::max(mx[arm],v);
                    if(e.switched)dest[2]+=e.weight*(v-mu);}
            }
            for(int arm=0;arm<2;++arm){auto dest=s+12+3*arm;dest[0]/=total+1;dest[1]=(mx[arm]-mu)*total/(total+1);dest[2]/=sw+1;}
        }
    }
    info[f*4]=n_permuted;info[f*4+1]=true_returns;info[f*4+2]=matchcount;info[f*4+3]=mixedcount;
 }
}
