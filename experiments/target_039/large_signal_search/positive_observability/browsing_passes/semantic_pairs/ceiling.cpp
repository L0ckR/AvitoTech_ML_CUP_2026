#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Event {double when;int a,b;};

extern "C" void ceilings(int n,const float* score,const int* item,const unsigned char* y,
                         const unsigned char* hit,double* result) {
    std::vector<double> d(n+1);for(int i=0;i<n;++i)d[i]=1./std::log2(2.+i);
    int p=std::accumulate(y,y+n,0);
    if(!p){result[0]=result[1]=1.;return;}
    double ideal=std::accumulate(d.begin(),d.begin()+p,0.);
    std::vector<int> order(n);std::iota(order.begin(),order.end(),0);
    auto native=[&](int a,int b) {
        if(score[a]!=score[b])return score[a]>score[b];
        if(y[a]!=y[b])return y[a]<y[b];
        return item[a]<item[b];
    };
    std::sort(order.begin(),order.end(),native);
    double best=0.,cur=0.;
    for(int i=0;i<n;++i)best+=d[i]*y[order[i]];
    // At 0+ hit members sort above nonmembers within any native tie.
    std::sort(order.begin(),order.end(),[&](int a,int b) {
        if(score[a]!=score[b])return score[a]>score[b];
        if(hit[a]!=hit[b])return hit[a]>hit[b];
        return native(a,b);
    });
    std::vector<int> rank(n),left,right;
    for(int i=0;i<n;++i){rank[order[i]]=i;cur+=y[order[i]]*d[i];(hit[order[i]]?left:right).push_back(order[i]);}
    best=std::max(best,cur);
    std::vector<Event> ev;
    for(int a:left)for(int b:right)if(score[b]>score[a])ev.push_back({double(score[b])-double(score[a]),a,b});
    std::sort(ev.begin(),ev.end(),[](auto a,auto b){return a.when<b.when;});
    // Simultaneous crossings: update every participating rank before evaluating this open interval.
    std::vector<int> change(n),touched;
    for(size_t i=0;i<ev.size();) {
        size_t j=i;
        do {
            int a=ev[j].a,b=ev[j].b;
            if(!change[a])touched.push_back(a);
            if(!change[b])touched.push_back(b);
            --change[a];++change[b];++j;
        } while(j<ev.size()&&ev[j].when==ev[i].when);
        for(int u:touched){cur+=y[u]*(d[rank[u]+change[u]]-d[rank[u]]);rank[u]+=change[u];change[u]=0;}
        best=std::max(best,cur);touched.clear();i=j;
    }
    // A looser ceiling: merge the two fixed ordered sequences arbitrarily with all outcomes known.
    std::vector<double> dp(right.size()+1);
    for(size_t j=1;j<=right.size();++j)dp[j]=dp[j-1]+d[j-1]*y[right[j-1]];
    for(size_t i=1;i<=left.size();++i){
        dp[0]+=d[i-1]*y[left[i-1]];
        for(size_t j=1;j<=right.size();++j)
            dp[j]=std::max(dp[j]+d[i+j-1]*y[left[i-1]],dp[j-1]+d[i+j-1]*y[right[j-1]]);
    }
    result[0]=best/ideal;result[1]=dp.back()/ideal;
}
