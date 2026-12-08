#include <algorithm>
#include <cmath>
#include <cstdint>

static float cosine(const int8_t* a, const int8_t* b) {
    int aa=0, bb=0, ab=0;
    for(int i=0;i<128;++i) {
        aa+=a[i]*a[i]; bb+=b[i]*b[i]; ab+=a[i]*b[i];
    }
    return ab/std::sqrt(std::max(1.f,float(aa)*float(bb)));
}

// Columns doc, raw ID, embedding index, category, target, original position.
extern "C" int extract(int n, const int* table,const int8_t* bank,int* out) {
    int size=0;
    for(int first=0;first<n;) {
        int end=first+1;
        while(end<n && table[6*end]==table[6*first]) ++end;
        for(int j=first;j<end;++j) {
            const int* item=table+6*j;
            if(item[4] || item[3]<0) continue;
            float best=1e20f;
            int bestw=-1, bestm=-1;
            const int8_t* vj=bank+128LL*item[2];
            for(int w=first;w<end;++w) {
                const int* win=table+6*w;
                int dw=win[5]-item[5];
                if(win[4]!=1 || win[3]!=item[3] || std::abs(dw)>8 || !dw) continue;
                float sw=cosine(vj, bank+128LL*win[2]);
                if(sw<.55f) continue;
                for(int m=first;m<end;++m) {
                    const int* alt=table+6*m;
                    int dm=alt[5]-item[5],gap=std::abs(alt[5]-win[5]);
                    if(alt[4] || alt[3]!=item[3] || gap>3 || dm*dw<=0 || std::abs(dm)>8) continue;
                    float sm=cosine(vj, bank+128LL*alt[2]);
                    if(sm<.55f || std::abs(sw-sm)>.10f) continue;
                    float loss=gap/3.f+std::abs(sw-sm)/.10f;
                    if(loss<best) {best=loss;bestw=w;bestm=m;}
                }
            }
            if(bestw>=0) {
                out[3*size]=j; out[3*size+1]=bestw; out[3*size+2]=bestm; ++size;
            }
        }
        first=end;
    }
    return size;
}

static int dot8(const int8_t* a,const int8_t* b) {
    int sum=0;
    for(int i=0;i<128;++i) sum+=a[i]*b[i];
    return sum;
}

extern "C" void serve(
    int groups, const int* offset, const int* order, const int* ids,const int8_t* cat,
    const int8_t* bank,const float* inv,const int* index,const int* owner,
    const float* real,const float* flip,float* out,int* num) {
    for(int g=0;g<groups;++g) {
        for(int j=offset[g];j<offset[g+1];++j) {
            int node=index[j];
            if(node<0 || inv[j]<=0 || cat[j]<0) continue;
            const int8_t* vj=bank+128LL*j;
            float direction[128]={};
            int count=0;
            for(int t=offset[g];t<offset[g+1] && count<4;++t) {
                int k=order[t];
                if(ids[j]==ids[k] || cat[j]!=cat[k] || !inv[k]) continue;
                const int8_t* vk=bank+128LL*k;
                if(dot8(vj,vk)*inv[j]*inv[k]<.55f) continue;
                ++count;
                for(int h=0;h<128;++h) direction[h]+=vk[h]*inv[k]-vj[h]*inv[j];
            }
            if(!count) continue;
            num[j]=count;
            const float* source[3]={real+128LL*node,flip+128LL*node,real+128LL*owner[node]};
            for(int a=0;a<3;++a) {
                float val=0;
                for(int h=0;h<128;++h) val+=direction[h]*source[a][h];
                out[3*j+a]=-val/count;
            }
        }
    }
}
