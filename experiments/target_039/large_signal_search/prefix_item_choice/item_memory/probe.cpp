#include <algorithm>
#include <cstdint>
extern "C" void calculate(int nq, const int32_t *items,const int32_t *queries,const int64_t *offset,
             const int32_t *perm,const uint8_t *held,const float *z,const float *q,float *out){
    for(int j=0;j<nq;j++){
        int gi=items[j];if(gi<0)continue;
        const float *w=q+64LL*queries[j];float one=-2,two=-2,three=-2,ms=0,heldmax=-2;int n=0,nh=0;
        for(int k=offset[gi];k<offset[gi+1];k++){
            int row=perm[k];float s=0;
            for(int h=0;h<64;h++)s+=z[64LL*row+h]*w[h];
            ms+=s;n++;
            if(s>=one){three=two;two=one;one=s;}
            else if(s>=two){three=two;two=s;} else if(s>three)three=s;
            if(held[row]){heldmax=std::max(heldmax,s);nh++;}
        }
        if(n){out[j*4]=one;out[j*4+1]=(one+(n>=2?two:0)+(n>=3?three:0))/std::min(n,3);out[j*4+2]=ms/n;}
        if(nh)out[j*4+3]=heldmax;
    }
}
