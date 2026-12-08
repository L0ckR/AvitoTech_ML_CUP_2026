#include <algorithm>
#include <cstdint>
#include <vector>

/* columns per donor: observed, repeated, has competitor, returned A, intermediate B,
   has specific anchor, A with specific anchor, B with specific anchor. */
namespace {
struct Event {int raw, cat, term, type, source, anchor;};
struct ItemMarks {int term; uint8_t flags;};
struct QueryMarks {int row; uint8_t flags;};
uint32_t next_random(uint32_t &state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state;
}

void score(bool escalation, const std::vector<Event>& events, const int* candidates_off, const int* candidate_row,
           const int* feed, const int64_t* hist_off, const int* history,
           std::vector<ItemMarks>& item, std::vector<QueryMarks>& query) {
    int size = events.size();
    item.clear(); query.clear();
    for (int a=0;a<size;++a) {
        const auto &x=events[a];
        if (x.raw<=0 || x.term<0 || candidates_off[x.term]==candidates_off[x.term+1]) continue;
        uint8_t flags=1;
        int next_x=size;
        if(escalation) {
            if(x.type>1) flags|=2;
        } else {
            for(int k=a+1;k<size;++k) if(events[k].raw==x.raw) {next_x=k; flags|=2; break;}
        }
        // Keep each query row only when the observed candidate met a personal anchor.
        auto found=[&](int other, uint8_t role) {
            if(other<0) return;
            for(int m=candidates_off[x.term];m<candidates_off[x.term+1];++m) {
                int r=candidate_row[m], q=feed[r];
                if(std::binary_search(history+hist_off[q],history+hist_off[q+1],other))
                    query.push_back({r,role});
            }
        };
        for(int k=std::max(0,a-12);k<std::min(size,a+13);++k) {
            const auto &y=events[k];
            if(y.raw<=0 || y.raw==x.raw || y.cat!=x.cat) continue;
            flags |= 4;
            uint8_t role = 32;
            if(escalation) {
                // Smaller raw depth is later. A later high-type action is paired with an earlier other listing.
                if(k>a && x.type>1 && y.type==1) {flags|=8;role|=64;}
                if(k<a && x.type==1 && y.type>1) {flags|=16;role|=128;}
                found(y.anchor,role);
                continue;
            }
            if(k>a && next_x<size && next_x>k && next_x-k<=12) {flags|=8;role|=64;}
            // y after x in array, locate a matching y on the other side of x.
            if(k>a) {
                for(int h=a-1; h>=std::max(0,a-12); --h) if(events[h].raw==y.raw && events[h].cat==y.cat) {
                    role|=128;flags|=16;break;
                }
            }
            found(y.anchor,role);
        }
        item.push_back({x.term,flags});
    }
}
}

extern "C" void collect(int escalation,int nr,int limit,int nt,int nq,const int* lookup,const int* offsets,
 const int* id,const int* cat,const int* type,const int* src,const int* semantic,const int* feedids,const int* bank,
 const int* co,const int* cr,const int* feed,const int64_t* ho,const int* hist,
 int* items,int* queries) {
    std::vector<Event> events;
    std::vector<ItemMarks> im;
    std::vector<QueryMarks> qm;
    for(int q=0;q<nr;++q) {
        events.clear();
        for(int k=offsets[q];k<offsets[q+1];++k) {
            bool eligible=escalation ? type[k]==1 || (type[k]>=2 && type[k]<=9 && src[k]==1) : type[k]==1 && src[k]==1;
            int key=eligible ? id[k] : -1;
            int term=key>0 && key<limit ? lookup[key] : -1;
            int anchor=escalation==2 ? semantic[k] : term;
            events.push_back({key,cat[k],term,type[k],src[k],anchor});
        }
        if(events.empty())continue;
        uint32_t rnd=uint32_t(feedids[q])*0x9e3779b9U+0x85ebca6bU;
        if(!rnd)rnd=1;
        for(int arm=0;arm<2;++arm) {
            if(arm) {
                std::vector<int> group;
                for(int a=0;a<int(events.size());++a) if(events[a].raw>0)group.push_back(a);
                auto cell=[&](int k){return std::make_pair(events[k].cat,events[k].source);};
                std::sort(group.begin(),group.end(),[&](int x,int y){return cell(x)<cell(y) || (cell(x)==cell(y) && x<y);});
                for(size_t a=0,b;a<group.size();a=b) {
                    b=a+1;while(b<group.size()&&cell(group[b])==cell(group[a]))++b;
                    for(size_t z=b-a;z>1;--z) {
                        size_t other=next_random(rnd)%z;
                        std::swap(events[group[a+z-1]],events[group[a+other]]);
                    }
                }
            }
            score(escalation,events,co,cr,feed,ho,hist,im,qm);
            std::sort(im.begin(),im.end(),[](auto a,auto b){return a.term<b.term;});
            std::sort(qm.begin(),qm.end(),[](auto a,auto b){return a.row<b.row;});
            for(int period=0;period<2;++period) if(bank[q]&(1<<period)) {
                int* oi=items+int64_t(period*2+arm)*nt*5;
                int* oq=queries+int64_t(period*2+arm)*nq*3;
                for(size_t a=0,b;a<im.size();a=b) {
                    b=a+1;int flags=im[a].flags;
                    while(b<im.size()&&im[b].term==im[a].term)flags|=im[b++].flags;
                    for(int j=0;j<5;++j)oi[int64_t(im[a].term)*5+j]+=int((flags>>j)&1);
                }
                for(size_t a=0,b;a<qm.size();a=b) {
                    b=a+1;int flags=qm[a].flags;
                    while(b<qm.size()&&qm[b].row==qm[a].row)flags|=qm[b++].flags;
                    for(int j=0;j<3;++j)oq[int64_t(qm[a].row)*3+j]+=int((flags>>(5+j))&1);
                }
            }
        }
    }
}
