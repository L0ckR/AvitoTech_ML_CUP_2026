// Compute exposure and the conditional ordered event transition separately for each donor and listing.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct Visit { int id,cat,term,low,follow,high,converted,depth,perm,mutable_cell; };
struct Event { int id, cat, type, src, depth; };

extern "C" int collect(int nr,int nterm,int lutlen,const int* lut,const int* off,const int* id,
    const int* cat,const int* type,const int* source,const int* bits,const int* fold,const int* feed,
    int* result,int64_t* total) {
    std::vector<Event> ev;std::vector<Visit> rows;std::vector<int> eligible;
    for(int r=0;r<nr;++r){
        ev.clear();rows.clear();eligible.clear();
        for(int k=off[r];k<off[r+1];++k) if(id[k]>0) ev.push_back({id[k],cat[k],type[k],source[k],k-off[r]});
        std::sort(ev.begin(),ev.end(),[](const Event&a,const Event&b){return a.id<b.id||(a.id==b.id&&a.depth>b.depth);});
        for(size_t a=0,b;a<ev.size();a=b){
            int key=ev[a].id;Visit v{key,ev[a].cat,key<lutlen?lut[key]:-1,0,0,0,0,999,0,0};
            for(b=a;b<ev.size()&&ev[b].id==key;++b){
                const Event& e=ev[b];bool higher=e.type>=2&&e.type<=9&&e.src==1;
                v.high+=higher;
                if(v.low && e.type>=1 && e.type<=9){
                    ++v.follow;v.converted|=higher;v.depth=e.depth;v.cat=e.cat;
                }
                v.low+=e.type==1;
            }
            v.perm=v.converted;
            if(v.follow)eligible.push_back(int(rows.size()));
            rows.push_back(v);
        }
        auto group=[&](int i){
            auto &v=rows[i];
            return (v.cat*3+(v.depth<32?0:v.depth<96?1:2))*2+int(v.follow>1);
        };
        std::sort(eligible.begin(),eligible.end(),[&](int a,int b){return group(a)<group(b)||(group(a)==group(b)&&rows[a].id<rows[b].id);});
        for(size_t a=0,b;a<eligible.size();a=b){
            b=a+1;while(b<eligible.size()&&group(eligible[b])==group(eligible[a]))++b;
            if(b==a+1)continue;
            uint32_t h=uint32_t(feed[r])*0x9e3779b9u+uint32_t(group(eligible[a]))*0x7feb352du;
            h^=h>>16;h*=0x846ca68bu;h^=h>>16;
            size_t shift=1+(h%(b-a-1));
            int positives=0;for(size_t k=a;k<b;++k)positives+=rows[eligible[k]].converted;
            for(size_t k=a;k<b;++k){
                auto& v=rows[eligible[k]];
                v.perm=rows[eligible[a+(k-a+shift)%(b-a)]].converted;
                v.mutable_cell=positives>0&&positives<int(b-a);
            }
        }
        for(int period=0;period<3;++period){
            if(!(bits[r]&(1<<period)))continue;
            int64_t* t=total+(period*2+fold[r])*15;
            ++t[0];t[1]+=int(ev.size());
            int* out=result+int64_t(period*2+fold[r])*nterm*10;
            for(auto &v:rows){
                std::array<int,10> counts{1,int(v.low>0),v.low,int(v.follow>0),v.follow,v.converted,v.perm,int(v.high>0),
                                          v.mutable_cell*v.converted,v.mutable_cell*v.perm};
                for(int j=0;j<10;++j)t[2+j]+=counts[j];
                t[12]+=v.perm!=v.converted;t[13]+=v.mutable_cell;t[14]+=v.term>=0;
                if(v.term>=0)for(int j=0;j<10;++j)out[int64_t(v.term)*10+j]+=counts[j];
            }
        }
    }
    return 0;
}
