#include <cstdint>
extern "C" void fill(int64_t n,const int* edges,const int* lookup,int* offset,int* docs){
    for(int64_t k=0;k<n;k++){int j=lookup[edges[2*k+1]];if(j>=0)docs[offset[j]++]=edges[2*k];}
}
extern "C" void shared(int n,const int* a,const int* b,const int* off,const int* doc,unsigned char* out){
    for(int i=0;i<n;i++){int s=off[a[i]],t=off[b[i]],e=off[a[i]+1],z=off[b[i]+1];out[i]=0;
        while(s<e&&t<z){int l=doc[s],r=doc[t];if(l==r){out[i]=1;break;}if(l<r)++s;else ++t;}}
}
