#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

struct Occ {int menu=0,past=0,added=0,untracked=0,t=-1;};
extern "C" void zeros(int menus,const int* off,const int* items,const int8_t* category,const int* context,
 const int* prev,const int* next,const int16_t* len,const uint64_t* token,const uint8_t* needed,
 uint8_t* status,int16_t* event){
    for(int d=0;d<menus;++d){
        if(!needed[d])continue;
        const int* c=context+8*d;const uint64_t* a=token+int64_t(prev[d])*256;
        const uint64_t* b=token+int64_t(next[d])*256;std::unordered_map<int,Occ> seen;
        for(int j=off[d];j<off[d+1];++j)++seen[items[j]].menu;
        for(int k=0;k<len[prev[d]];++k){auto it=seen.find(uint32_t(a[k]));if(it!=seen.end())++it->second.past;}
        for(int k=0;k<c[4];++k){auto it=seen.find(uint32_t(b[k]));if(it!=seen.end()){it->second.t=k;++it->second.added;}}
        for(int k=c[4]+c[5];k<len[next[d]];++k){auto it=seen.find(uint32_t(b[k]));if(it!=seen.end())++it->second.untracked;}
        for(int j=off[d];j<off[d+1];++j){
            auto e=seen[items[j]];
            if(items[j]<=0 || e.menu!=1 || e.past || e.untracked || e.added>1)status[j]=2;
            else if(e.added==1){
                if(int((b[e.t]>>32)&255)==category[j]){status[j]=1;event[j]=e.t;}else status[j]=2;
            }
        }
    }
}
extern "C" int intervals(int np,const int* off,const int* iid,const int16_t* pos,const int8_t* cat,const int8_t* target,
 const uint8_t* status,const int16_t* slot,const int* menu,const int* left,const int* right,int* count,int* buf){
    int at=0;
    for(int p=0;p<np;++p){
        int doc=menu[p],lo=off[doc],hi=off[doc+1],a=left[p],b=right[p];
        for(int k=lo;k<hi;++k){
            int val=pos[k];if(!(val>a && val<b) || target[k])continue;
            int mirror=(val-a<=b-val)?2*a-val:2*b-val;int out=-1,best=3;
            for(int q=lo;q<hi;++q){
                if(target[q] || cat[q]!=cat[k] || iid[q]==iid[k] || (pos[q]>=a && pos[q]<=b))continue;
                int err=std::abs(pos[q]-mirror);
                if(err<best || (err==best && err<=2 && iid[q]<iid[out])){out=q;best=err;}
            }
            int row[7]={k-lo,int(status[k]),int(slot[k]),out<0?-1:out-lo,
                out<0?-1:int(status[out]),out<0?-1:int(slot[out]),out<0?-1:best};
            std::copy(row,row+7,buf+int64_t(at)*7);++at;++count[p];
        }
    }
    return at;
}
