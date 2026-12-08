#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
using V=std::array<float,128>;
constexpr int D=57;
static float dot(const V &a,const V &b) {
    float s=0;
    #pragma omp simd reduction(+:s)
    for(int k=0;k<128;k++) s+=a[k]*b[k];
    return s;
}
static V unit(const int8_t* raw) {
    V r{}; float n=0;
    for(int k=0;k<128;k++){r[k]=raw[k]; n+=r[k]*r[k];}
    float s=1.f/std::max(std::sqrt(n),1.f);
    for(float &x:r) x*=s;
    return r;
}
static V get(const int8_t* table,int index) {
    if(index<0) return V{};
    return unit(table+int64_t(index)*128);
}
static void add(V& a,const V& b){for(int k=0;k<128;k++) a[k]+=b[k];}
static void divide(V& a,int n){const float s=1.f/std::max(1,n);for(float& x:a)x*=s;}
extern "C" int dimension(){return D;}
extern "C" void design(int lo,int hi,const int64_t* off,const int32_t* ci,const int8_t* cc,
    const float* raw,const int32_t* hist,const int8_t* hcat,const int16_t* hn,const int8_t* user,
    const int8_t* table,const float* truth,const float* sham,float* out,float* response){
    #pragma omp parallel for schedule(dynamic,8) num_threads(3)
    for(int j=lo;j<hi;j++){
        int n=off[j+1]-off[j]; auto u=unit(user+int64_t(j)*128);
        std::array<V,4> window{},last{};std::array<int,4> nw{};
        std::array<V,128> bycat{}; std::array<int,128> nc{},hc{};
        V slate{},t{},s{};std::vector<V> cand(n);
        for(int a=0;a<hn[j];a++){
            int k=int64_t(j)*256+a,cat=hcat[k];
            if(cat>=0)hc[cat]++;
            if(hist[k]<0)continue;
            auto v=get(table,hist[k]); if(dot(v,v)<.5f)continue;
            if(a<4)last[a]=v;
            int w=a<8?0:a<32?1:a<128?2:3;
            add(window[w],v);nw[w]++;
            if(cat>=0){add(bycat[cat],v);nc[cat]++;}
        }
        for(int k=0;k<4;k++)divide(window[k],nw[k]);
        for(int k=0;k<128;k++)if(nc[k])divide(bycat[k],nc[k]);
        for(int i=0;i<n;i++){cand[i]=get(table,ci[off[j]+i]);add(slate,cand[i]);}
        divide(slate,n);
        if(truth){std::copy_n(truth+int64_t(j)*128,128,t.begin()); std::copy_n(sham+int64_t(j)*128,128,s.begin());}
        for(int i=0;i<n;i++){
            int64_t row=off[j]+i,local=row-off[lo]; const V& v=cand[i];
            float* x=out+local*D; int cat=cc[row];
            std::array<float,13> z{};
            z[0]=dot(u,v);z[1]=dot(slate,v);
            for(int k=0;k<4;k++) z[2+k]=dot(window[k],v);
            for(int k=0;k<4;k++) z[6+k]=dot(last[k],v);
            z[10]=cat>=0?dot(bycat[cat],v):0;
            z[11]=cat>=0?float(hc[cat])/std::max(1,int(hn[j])):0;
            z[12]=*std::max_element(z.begin()+6,z.begin()+10);
            int col=0;
            for(float a:z)x[col++]=a;
            for(float a:z)x[col++]=a*a;
            for(int k=1;k<13;k++)x[col++]=z[0]*z[k];
            for(int k=2;k<6;k++)x[col++]=z[11]*z[k];
            for(int k=0;k<5;k++){
                float a=raw[row*5+k];x[col++]=a;x[col++]=a*a;x[col++]=a*z[0];
            }
            if(truth){response[local*2]=8*dot(v,t);response[local*2+1]=8*dot(v,s);}
        }
    }
}
