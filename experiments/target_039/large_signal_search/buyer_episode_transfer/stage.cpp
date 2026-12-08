#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
static uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
extern "C" void process(int n,int production,const int32_t* off,const int32_t* hof,
 const int8_t* hist,const int32_t* feed,const int32_t* item,const int8_t* cat,
 const int16_t* pos,const int8_t* target,const float* x,int32_t* meta,float* value,int8_t* mode){
 #pragma omp parallel for num_threads(3) schedule(static,64)
 for(int f=0;f<n;f++){
    std::vector<int> runs;int headlen=0;const int a=off[f],b=off[f+1],ha=hof[f],hb=hof[f+1];
    std::array<int,128> count{};
    for(int j=ha;j<hb;j++){int c=hist[j];if(c<=0)continue;if(runs.empty()||c!=runs.back()){runs.push_back(c);count[c]++;}if(runs.size()==1)headlen++;}
    int* m=meta+f*13;float* z=value+f*6;std::fill(m,m+13,-1);std::fill(z,z+6,0);
    m[0]=runs.empty()?-1:runs.front();m[1]=runs.size();m[2]=headlen;m[3]=hb-ha;m[4]=b-a;m[5]=0;m[6]=0;
    if(runs.empty())continue;
    auto classify=[&](int c,int head){return c==head?1:c>0&&count[c]>=2?-1:0;};
    std::vector<int> yes,no;
    int last=-1,reached=-1;
    for(int j=a;j<b;j++){int h=classify(cat[j],runs[0]);mode[j]=h;m[5]+=h==1;m[6]+=h==-1;
        last=std::max(last,int(pos[j]));if(target[j])reached=std::max(reached,int(pos[j]));}
    if(!m[5]||!m[6])continue;
    for(int j=a;j<b;j++){if(!mode[j])continue;int p=pos[j];
        if(production&&(p<=0||p>=last||(last<30&&p==last-2)||(!target[j]&&p>=reached)))continue;
        if(target[j])yes.push_back(j);else no.push_back(j);}
    double best=std::numeric_limits<double>::infinity();int win=-1,lose=-1;
    uint64_t tie=0;
    for(int p:yes)for(int q:no){
        if(mode[p]==mode[q])continue;
        int dp=production?std::abs(pos[p]-pos[q]):0;
        if(production&&dp>8)continue;
        double cost=double(dp)/8.;
        for(int k=0;k<5;k++)cost+=std::abs(x[p*5+k]-x[q*5+k]);
        uint64_t h=mix((uint64_t(std::min(item[q],item[p]))<<32)^uint32_t(std::max(item[q],item[p]))^mix(feed[f]));
        if(cost<best||(cost==best&&h<tie)){win=p;lose=q;tie=h;best=cost;}
    }
    if(win<0)continue;
    int active=mode[win]>0?win:lose,ret=mode[win]<0?win:lose;
    m[7]=active-a;m[8]=ret-a;m[9]=cat[ret];m[10]=mode[win];m[11]=production?pos[active]-pos[ret]:0;
    // Compare the same witnessed alternative roles after rotating the old episode order.
    int shift=1+mix(feed[f]+18447ULL)%(runs.size()-1);
    int fake=classify(cat[win],runs[shift])-classify(cat[lose],runs[shift]);
    m[12]=(fake>0)-(fake<0);
    for(int k=0;k<5;k++)z[k]=x[active*5+k]-x[ret*5+k];
    z[5]=std::log((1.+m[5])/(1.+m[6]));
 }
}
