#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int build(int layers,const int32_t* where,const int32_t* offsets,const int8_t* cats,
                     const float* x,const uint16_t* r2,const uint8_t* histlen,const int8_t* hc,
                     const int8_t* ht,const int8_t* hs,int32_t* local,int8_t* groups,float* out){
    constexpr int C=64,D=36;
    const int pre[]={4,16,64,128};
    int outrow=0;
    for(int j=0;j<layers;++j){
        int f=where[j], begin=offsets[f],end=offsets[f+1],n=end-begin,h=histlen[f];
        if(h>128||n<1)return -1;
        int occ[C]={},fresh[C],prefix[C][4]={},types[C][6]={},src[C][4]={};
        double xs[C][5]={},rs[C][5]={},sx[5]={},sr[5]={};
        double mx[C][5];
        std::fill(fresh,fresh+C,-1);
        for(int c=0;c<C;++c)std::fill(mx[c],mx[c]+5,-1e30);
        for(int k=begin;k<end;++k){
            int c=cats[k];
            if(c<0||c>=C)return -2;
            ++occ[c];
            for(int m=0;m<5;++m){
                double v=x[int64_t(k)*5+m],r=r2[int64_t(k)*5+m]/(2.*n);
                xs[c][m]+=v;rs[c][m]+=r;mx[c][m]=std::max(mx[c][m],v);sx[m]+=v;sr[m]+=r;
            }
        }
        for(int k=0;k<h;++k){
            int64_t q=int64_t(f)*128+k;
            int c=hc[q];if(c<0||c>=C)return -3;
            if(!occ[c])continue;
            if(fresh[c]<0)fresh[c]=k;
            for(int m=0;m<4;++m)prefix[c][m]+=k<pre[m];
            int t=ht[q],s=hs[q];++types[c][t>=1&&t<=5?t-1:5];++src[c][s>=0&&s<=2?s:3];
        }
        for(int c=0;c<C;++c){
            if(!occ[c])continue;
            local[outrow]=f;groups[outrow]=c;
            float* dest=out+int64_t(outrow++)*D;
            for(int m=0;m<4;++m){
                dest[2*m]=float(prefix[c][m])/std::max(1,std::min(h,pre[m]));
                dest[2*m+1]=std::log1p(double(prefix[c][m]));
            }
            for(int m=0;m<6;++m)dest[8+m]=float(types[c][m])/std::max(1,h);
            for(int m=0;m<4;++m)dest[14+m]=float(src[c][m])/std::max(1,h);
            dest[18]=fresh[c]>=0?float(fresh[c])/std::max(1,h-1):1;
            dest[19]=fresh[c]>=0;dest[20]=float(occ[c])/n;
            for(int m=0;m<5;++m){
                dest[21+m]=xs[c][m]/occ[c]-sx[m]/n;
                dest[26+m]=mx[c][m]-sx[m]/n;
                dest[31+m]=rs[c][m]/occ[c]-sr[m]/n;
            }
        }
    }
    return outrow;
}
