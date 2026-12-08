#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <numeric>

static uint64_t mix(uint64_t x){
    x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;return x^(x>>31);
}
extern "C" void mark(int n,const int* feed,const int* off,const int* id,const int8_t* typ,const int8_t* src,const int8_t* cat,
        const int64_t* ptr,const int* ank,const int* cand,int16_t* out){
    #pragma omp parallel for schedule(dynamic,16)
    for(int i=0;i<n;i++){
        int start=off[i],size=off[i+1]-start; if(size>256)std::abort();
        std::array<int,256> seq,original,sham,blocked;std::array<uint64_t,256> key;
        for(int p=0;p<size;p++){
            int ix=start+p;if(typ[ix]<0||src[ix]<0||cat[ix]<0)std::abort();
            seq[p]=p; original[p]=256*int(typ[ix])+int(src[ix]);
            blocked[p]=int(cat[ix])*3+(p>=16)+(p>=64);
            key[p]=mix(uint64_t(uint32_t(feed[i]))*0xd6e8feb86659fd93ull+uint32_t(p)+741911);
        }
        std::sort(seq.begin(),seq.begin()+size,[&](int a,int b){return blocked[a]==blocked[b]?key[a]<key[b]:blocked[a]<blocked[b];});
        for(int a=0,b;a<size;a=b){
            b=a+1;while(b<size&&blocked[seq[a]]==blocked[seq[b]])++b;
            for(int j=a;j<b;j++)sham[seq[j]]=original[seq[a+((j-a+(b-a)/2)%(b-a))]];
        }
        for(int64_t z=ptr[i];z<ptr[i+1];z++){
            int a=ank[z],c=cand[z];int pa=-1,pc=-1,follow=-1,prior=-1,ca=0,cc=0;
            for(int j=0;j<size;j++){
                if(id[start+j]==a){if(pa<0)pa=j;ca++;}
                if(id[start+j]==c){if(pc<0)pc=j;cc++;}
            }
            if(pa<0)std::abort();
            for(int j=pa-1;j>=0;j--)if(id[start+j]>0&&id[start+j]!=a){follow=j;break;}
            for(int j=pa+1;j<size;j++)if(id[start+j]>0&&id[start+j]!=a){prior=j;break;}
            auto *r=out+z*12;
            r[0]=pa;r[1]=pc;r[2]=original[pa];r[3]=pc<0?-1:original[pc];r[4]=sham[pa];r[5]=pc<0?-1:sham[pc];
            r[6]=follow<0?-1:original[follow];r[7]=follow<0?-1:sham[follow];r[8]=prior<0?-1:original[prior];r[9]=prior<0?-1:sham[prior];
            r[10]=ca;r[11]=cc;
        }
    }
}
