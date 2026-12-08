#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

constexpr int COLS=15,CNT=25;
enum {Feed,Uid,Time,Hlen,Hid,Hidx,Hcat,Htype,Hsrc,Offsets,Item,Idx,Cat,Pos,Target};
struct Doc {
  const uintptr_t* base;
  int row;
  template<typename T> const T* a(int c) const {return reinterpret_cast<const T*>(base[c]);}
  template<typename T> const T* h(int c) const {return a<T>(c)+128*row;}
  int length() const {return a<uint8_t>(Hlen)[row];}
};
double cosine(int a,int b,const int8_t* bank){
    if(a<0 || b<0)return -2;
    const int8_t* x=bank+int64_t(a)*128;const int8_t* y=bank+int64_t(b)*128;
    int d=0,aa=0,bb=0;for(int j=0;j<128;++j){d+=x[j]*y[j];aa+=x[j]*x[j];bb+=y[j]*y[j];}
    return aa && bb ? d/std::sqrt(double(aa)*bb) : -2;
}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
int align(const Doc& a,const Doc& b){
    const int n=a.length(),m=b.length();if(n<8 || m<8)return -1;
    std::set<int> initial(a.h<int>(Hid),a.h<int>(Hid)+8);if(initial.size()<3)return -1;
    auto equal=[&](int j,int k){return a.h<int>(Hid)[j]==b.h<int>(Hid)[k] &&
        a.h<int8_t>(Hcat)[j]==b.h<int8_t>(Hcat)[k] && a.h<int8_t>(Htype)[j]==b.h<int8_t>(Htype)[k] && a.h<int8_t>(Hsrc)[j]==b.h<int8_t>(Hsrc)[k];};
    int found=-1;
    for(int pos=0;pos<=m-8;++pos){int k=0;while(k<8 && equal(k,k+pos))++k;
        if(k==8){if(found>=0)return -1;found=pos;}}
    if(found<0)return -1;
    int require=std::min(16,m-found);if(n<require)return -1;
    for(int k=8;k<require;++k)if(!equal(k,k+found))return -1;
    return found;
}
struct Candidate {int id,ix,pos,target;};
extern "C" void collect(int size,int cut,const uintptr_t* data,const int* order,const int* part,const int* row,
  const int* uid,const int* time,const int* feed,const int8_t* bank,int64_t* counts,const char* work){
    std::string path(work);FILE* cases=fopen((path+"/paired.part").c_str(),"wb");
    FILE* retained=fopen((path+"/confirmed-menus.part").c_str(),"wb");
    FILE* foreign=fopen((path+"/foreign.part").c_str(),"wb");
    for(int k=0;k<size;++k){
        int now=order[k],bucket=time[now]>=cut;int64_t* s=counts+bucket*CNT;
        Doc b{data+part[now]*COLS,row[now]};int n=b.length();const int* h=b.h<int>(Hidx);
        int valid=0;for(int j=0;j<n-1;++j)valid+=(h[j]>=0 && h[j+1]>=0 && h[j]!=h[j+1]);
        ++s[0];s[2]+=valid;if(uid[now]<=0)continue;++s[1];s[3]+=valid;
        if(k==0)continue;int old=order[k-1];
        if(uid[now]!=uid[old] || time[now]<=time[old])continue;
        // No unique predecessor when either timestamp bucket has other records of this buyer.
        if((k>1 && uid[order[k-2]]==uid[now] && time[order[k-2]]==time[old]) ||
           (k+1<size && uid[order[k+1]]==uid[now] && time[order[k+1]]==time[now]))continue;
        ++s[4];s[5]+=valid;Doc a{data+part[old]*COLS,row[old]};int added=align(a,b);
        if(added<0)continue;++s[6];if(!added)continue;
        bool matched_feed=false,geometric_feed=false;const int* hs=b.h<int>(Hid);
        for(int j=0;j<added && j<n-1;++j){
            if(h[j]<0 || h[j+1]<0 || h[j]==h[j+1])continue;
            ++s[7];if(time[old]<cut)++s[17];
            int id=hs[j],c=b.h<int8_t>(Hcat)[j];
            if(std::count(hs,hs+added,id)!=1 || std::find(a.h<int>(Hid),a.h<int>(Hid)+a.length(),id)!=a.h<int>(Hid)+a.length()){
                ++s[20];continue;}
            int pre[4]{-1,-1,-1,-1},np=0;
            for(int l=0;l<a.length() && np<4;++l)if(a.h<int8_t>(Hcat)[l]==c && a.h<int>(Hidx)[l]>=0){
                int ix=a.h<int>(Hidx)[l];if(std::find(pre,pre+np,ix)==pre+np)pre[np++]=ix;}
            if(time[old]>=cut){int z[12]={id,h[j],c,uid[now],time[old],feed[old],feed[now],j,pre[0],pre[1],pre[2],pre[3]};
                fwrite(z,sizeof(int),12,foreign);++s[22];}
            int lo=a.a<int>(Offsets)[a.row],hi=a.a<int>(Offsets)[a.row+1];int hit=-1,occ=0;
            for(int k=lo;k<hi;++k)if(a.a<int>(Item)[k]==id){hit=k;++occ;}
            if(!occ)continue;++s[8];
            if(occ!=1 || a.a<int8_t>(Target)[hit]!=1 || a.a<int>(Idx)[hit]!=h[j] || a.a<int8_t>(Cat)[hit]!=c)continue;
            ++s[9];matched_feed=true;if(np)++s[24];
            int later4=j>=4 && h[j-4]>=0 && h[j-4]!=h[j] && h[j-4]!=h[j+1] ? hs[j-4] : -1;
            int menu[23]={uid[now],feed[old],feed[now],part[old],row[old],part[now],row[now],
                          time[old],time[now],j,id,hit-lo,a.a<int16_t>(Pos)[hit],later4};

            std::vector<Candidate> group;
            for(int k=lo;k<hi;++k)if(k!=hit && a.a<int8_t>(Target)[k]==0 && a.a<int8_t>(Cat)[k]==c && a.a<int>(Idx)[k]>=0){
                int other=a.a<int>(Item)[k];if(other==id)continue;int repeats=0;
                for(int l=lo;l<hi;++l)repeats+=a.a<int>(Item)[l]==other;
                if(repeats==1)group.push_back({other,a.a<int>(Idx)[k],a.a<int16_t>(Pos)[k],0});}
            s[10]+=!group.empty();s[11]+=group.size()>=3;
            int pos=a.a<int16_t>(Pos)[hit],around=0,above=0,near=0,sem=0,nearpos=0;bool emitted=false;
            auto interest=[&](int v){double best=-2;for(int k=0;k<np;++k)best=std::max(best,cosine(v,pre[k],bank));return best;};
            double this_interest=interest(h[j]);
            for(auto v:group){
                bool pc=std::abs(v.pos-pos)<=10;
                around+=pc;above+=v.pos<pos;
                sem+=this_interest>=.70 && interest(v.ix)>=.70;
                double sim=cosine(h[j],v.ix,bank);near+=sim>=.85;nearpos+=pc && sim>=.85;
                if(!pc || !np)continue;
                int z[18]={uid[now],feed[old],feed[now],time[old],time[now],id,v.id,h[j],v.ix,c,pos,v.pos,pre[0],pre[1],pre[2],pre[3],j,int(sim>=.85)};
                fwrite(z,sizeof(int),18,cases);emitted=true;
            }
            menu[14]=int(group.size());menu[15]=around;menu[16]=above;menu[17]=sem;menu[18]=near;menu[19]=nearpos;
            menu[20]=np;menu[21]=std::any_of(group.begin(),group.end(),[&](Candidate v){return v.id==later4;});
            menu[22]=j+8<added;
            fwrite(menu,sizeof(int),23,retained);
            s[12]+=around>=3;s[13]+=above>=3;s[14]+=sem>=3;s[15]+=near>=3;s[16]+=nearpos>=3;
            s[23]+=around>=1;s[21]+=emitted;geometric_feed|=near>=3;
        }
        s[18]+=matched_feed;s[19]+=geometric_feed;
    }
    fclose(cases);fclose(foreign);fclose(retained);
    for(auto file:{"paired","confirmed-menus","foreign"})
        std::rename((path+"/"+file+".part").c_str(),(path+"/"+file+".bin").c_str());
}
