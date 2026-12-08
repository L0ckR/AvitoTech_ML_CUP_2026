#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int D=24, K=4, NNEG=5;
constexpr float weights[K]={8,4,2,1};
uint64_t draw(uint64_t &state) {
    state^=state>>12;state^=state<<25;state^=state>>27;
    return state*2685821657736338717ULL;
}
int negative(uint64_t &rng, const int32_t *table, int mask, int target) {
    int n;
    do { n=table[uint32_t(draw(rng)>>32)&mask]; } while(n==target);
    return n;
}
float sigmoid(float v) {
    static const struct Table {
        float t[4097];
        Table() {for(int i=0;i<=4096;++i)t[i]=1.f/(1.f+std::exp(-(i/256.f-8.f)));}
    } lut;
    return lut.t[std::clamp(int((v+8.f)*256+.5f),0,4096)];
}
float dot(const float *x, const float *y) {
    float r=0;
    for(int d=0;d<D;++d)r+=x[d]*y[d];
    return r;
}
struct Context {
    int ids[K]{}, pos[K]{}, size=0;
    void add(int id, int p) {
        int q=0;
        while(q<size && ids[q]!=id)++q;
        if(q==size && size<K)++size;
        for(int k=std::min(q,K-1);k>0;--k){ids[k]=ids[k-1];pos[k]=pos[k-1];}
        ids[0]=id;pos[0]=p;
    }
    int hidden(int p,const float *input,float *h,float *portion) const {
        int n=0; float total=0;
        while(n<size && pos[n]-p<=16)total+=weights[n++];
        for(int k=0;k<n;++k){
            portion[k]=weights[k]/total;
            const float *v=input+size_t(ids[k])*D;
            for(int d=0;d<D;++d)h[d]+=portion[k]*v[d];
        }
        return n;
    }
};
struct Model {
    float *input, *output, *bias;
    const int32_t *noise;
    int noise_mask;
    uint64_t rng;
    void update(int target,const Context &context,int used,const float *h,const float *portion,float lr) {
        float dh[D]{};
        for(int round=0;round<=NNEG;++round){
            int y=round==0 ? target : negative(rng,noise,noise_mask,target);
            float *v=output+size_t(y)*D;
            float step=lr*(float(round==0)-sigmoid(dot(h,v)+bias[y]));
            for(int d=0;d<D;++d){dh[d]+=step*v[d];v[d]+=step*h[d];}
            bias[y]+=step;
        }
        for(int k=0;k<used;++k){
            float *v=input+size_t(context.ids[k])*D;
            for(int d=0;d<D;++d)v[d]+=portion[k]*dh[d];
        }
    }
    void measure(int target,const float *h,const int32_t *shuffled,double *m) {
        float r=dot(h,output+size_t(target)*D), s=r+bias[target];
        double beaten=0;
        for(int j=0;j<NNEG;++j){
            int y=negative(rng,noise,noise_mask,target);
            float sy=dot(h,output+size_t(y)*D)+bias[y];
            beaten+=double(s>sy)+.5*double(s==sy);
        }
        m[0]+=1;m[1]+=beaten;m[2]+=1./(1.+NNEG-beaten);
        int y=shuffled[target];
        if(y){
            float sham=dot(h,output+size_t(y)*D);
            m[3]+=1;m[4]+=double(r>sham)+.5*double(r==sham);
        }
    }
};
}

extern "C" int pass(int mode,int nr,const int32_t *meta,const int32_t *items,
    const uint8_t *kind,const int32_t *local,const int8_t *hsrc,
    const int32_t *mapping,int universe,const int32_t *hidx,const int8_t *hcat,
    const int16_t *book,int nbook,int32_t *topic,float *input,float *out,float *bias,
    const int32_t *noise,int nnoise,float lr,uint64_t *state,int64_t *stats,
    const int32_t *shuffled,double *metrics) {
    Model m{input,out,bias,noise,nnoise-1,*state};
    for(int b=0;b<nr;++b){
        int row=local[b];if(row<0)continue;
        int offset=meta[5*b+3],len=meta[5*b+4],uid=meta[5*b];
        if(len<0 || len>256)return 1;
        ++stats[0];stats[1]+=len;
        int32_t seen[512]{};
        Context context;
        for(int p=len-1;p>=0;--p){
            int id=items[offset+p];
            if(id<=0)continue;
            if(id>=universe)return 2;
            uint32_t hash=(uint32_t(id)*2654435761U)>>23;
            while(seen[hash] && seen[hash]!=id)hash=(hash+1)&511;
            bool fresh=!seen[hash];seen[hash]=id;
            if(p>=128)continue;
            int q=mapping[id];
            if(!q)continue;
            if(fresh && kind[offset+p]==1 && hsrc[row*128+p]==1){
                ++stats[2];
                if(mode==1){
                    int ix=hidx[row*128+p],c=hcat[row*128+p];
                    if(ix>=nbook || c<0 || c>=64)return 3;
                    int group=c*65+(ix<0?64:book[ix]/64);
                    if(topic[q]==-1)topic[q]=group;
                    else if(topic[q]!=group)topic[q]=-2;
                }
                if(context.size && context.pos[0]-p<=16){
                    ++stats[3];
                    // Sampling is deterministic in donor ID and event index, independent of noise/target ID.
                    uint64_t key=(uint64_t(uint32_t(uid))<<32)|uint32_t(p);
                    key^=key>>30;key*=0xbf58476d1ce4e5b9ULL;key^=key>>27;key*=0x94d049bb133111ebULL;key^=key>>31;
                    if(mode!=3 || (key&7)==0){
                        float h[D]{},portion[K]{};
                        int used=context.hidden(p,input,h,portion);
                        if(!used)return 4;
                        ++stats[4];stats[5]+=used;
                        if(mode==3)m.measure(q,h,shuffled,metrics);
                        else m.update(q,context,used,h,portion,lr);
                    }
                }
            }
            context.add(q,p);
        }
    }
    *state=m.rng;
    return 0;
}
