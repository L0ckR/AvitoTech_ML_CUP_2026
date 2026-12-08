#include <cstdint>
#include <algorithm>
#include <set>
static int item(uint64_t t){return int(uint32_t(t));}
static int cat(uint64_t t){return int((t>>32)&255);}
static int kind(uint64_t t){return int((t>>40)&255);}
static int src(uint64_t t){return int((t>>48)&255);}

int alignment(const uint64_t* old,int n,const uint64_t* newer,int m,int& added,int& shared,int allow_tail){
    if(n<8)return 5;
    std::set<int> distinct;for(int j=0;j<8;++j)if(item(old[j])>0)distinct.insert(item(old[j]));
    if(distinct.size()<3)return 5;
    int match=-1;for(int k=0;k+8<=m;++k){
        if(std::equal(old,old+8,newer+k)){if(match>=0)return 7;match=k;}}
    if(match<0)return 6;
    added=match;int tail=m-match;shared=0;
    while(shared<std::min(n,tail) && old[shared]==newer[match+shared])++shared;
    if(allow_tail && shared>=16)return 1;
    if(tail>n)return 10;
    if(tail<16)return 8;
    if(shared!=tail)return 9;
    return 1;
}

extern "C" void label(int n,int allow_tail,const int* offset,const int* iid,const int8_t* category,const int8_t* target,
 const int* slot_old,const int* slot_new,const int16_t* lengths,const uint64_t* history,int* context,
 uint8_t* status,uint8_t* why,int8_t* type,int8_t* source,int16_t* eventslot,int16_t* oldcode){
    for(int d=0;d<n;++d){
        int* ctx=context+8*d;bool excluded=ctx[6]==2 || ctx[6]==3;
        const uint64_t* old=nullptr;const uint64_t* recent=nullptr;int added=-1,shared=-1,prevn=0;
        if(slot_old[d]>=0 && slot_new[d]>=0 && ctx[6]==0){
            old=history+int64_t(slot_old[d])*256;recent=history+int64_t(slot_new[d])*256;
            prevn=lengths[slot_old[d]];
            ctx[6]=alignment(old,prevn,recent,lengths[slot_new[d]],added,shared,allow_tail);ctx[4]=added;ctx[5]=shared;
        }
        int lo=offset[d],hi=offset[d+1];
        for(int i=lo;i<hi;++i){
            if(!target[i])continue;
            if(excluded){status[i]=5;continue;}
            if(ctx[6]!=1){status[i]=4;continue;}
            int id=iid[i],count=0,prior=0,j0=-1;
            for(int j=0;j<prevn;++j){
                prior+=item(old[j])==id;
                if(oldcode[i]<0 && cat(old[j])==category[i])oldcode[i]=int16_t(256*kind(old[j])+src(old[j]));}
            for(int j=0;j<added;++j)if(item(recent[j])==id){j0=j;++count;}
            uint8_t flags=0;
            if(id<=0)flags|=1;
            if(std::count(iid+lo,iid+hi,id)!=1)flags|=2;
            if(prior)flags|=4;
            if(count>1)flags|=8;
            if(count==1 && cat(recent[j0])!=category[i])flags|=16;
            if(allow_tail && !prior && shared>=16){
                for(int j=added+shared;j<lengths[slot_new[d]];++j)if(item(recent[j])==id){flags|=32;break;}}
            why[i]=flags;
            if(flags&47){status[i]=3;continue;}
            if(!count){status[i]=2;continue;}
            status[i]=1;type[i]=kind(recent[j0]);source[i]=src(recent[j0]);eventslot[i]=j0;
        }
    }
}
