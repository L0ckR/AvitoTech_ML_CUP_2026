// Build exact buyer-postings lists and intersect them for every candidate/history pair.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
template<class Row> std::vector<Row> read_rows(const fs::path &p) {
    const auto bytes=fs::file_size(p);
    if(bytes%sizeof(Row)) throw std::runtime_error("bad row size: "+p.string());
    std::vector<Row> result(bytes/sizeof(Row));
    std::ifstream in(p,std::ios::binary);
    if(bytes && !in.read(reinterpret_cast<char*>(result.data()),bytes)) throw std::runtime_error(p.string());
    return result;
}
struct Triple {int term, doc, code;};
struct Pair {int q, term;};
struct History {int q, term, age;};
struct Visit {int doc, code;};
struct Hit {int term, age, next; float weight;};
struct Score {float degree, witnesses, strength, nearby, shuffled, next, target_type;};
static_assert(sizeof(Score)==7*sizeof(float));

int main(int argc,char** argv) {
    if(argc!=2) throw std::runtime_error("expected directory");
    fs::path root=argv[1];
    auto lengths=read_rows<int>(root/"length.bin");
    auto postings=read_rows<Triple>(root/"postings.bin");
    auto history=read_rows<History>(root/"history.bin");
    auto query=read_rows<Pair>(root/"query.bin");
    auto controls=read_rows<int>(root/"matched.bin");
    int nterms=0;
    for(auto &p:postings)nterms=std::max(nterms,p.term+1);
    for(auto &h:history)nterms=std::max(nterms,h.term+1);
    for(auto &q:query)nterms=std::max(nterms,q.term+1);
    std::vector<int> offsets(nterms+1,0);
    for(auto &p:postings)++offsets[p.term+1];
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cursor=offsets;
    std::vector<Visit> visits(postings.size());
    for(auto &p:postings)visits[cursor[p.term]++]={p.doc,p.code};
    postings.clear(); postings.shrink_to_fit();
    const int nq=query.back().q+1;
    if(controls.size()!=size_t(nq))throw std::runtime_error("query-control size");
    std::vector<int> hist_offsets(nq+1);
    for(auto &h:history)++hist_offsets[h.q+1];
    std::partial_sum(hist_offsets.begin(),hist_offsets.end(),hist_offsets.begin());
    std::vector<int> position_start(lengths.size()+1);
    std::partial_sum(lengths.begin(),lengths.end(),position_start.begin()+1);
    std::vector<uint8_t> shuffled_pos(position_start.back());
    std::mt19937 generator(8312026);
    for(size_t j=0;j<lengths.size();++j){
        auto first=shuffled_pos.begin()+position_start[j];
        std::iota(first,first+lengths[j],0);
        std::shuffle(first,first+lengths[j],generator);
    }
    std::vector<int> head(lengths.size(),-1), touched;
    std::vector<Hit> edges;
    std::ofstream out(root/"scores.bin",std::ios::binary);
    long long supported=0;
    for(size_t first=0,last;first<query.size();first=last) {
        int q=query[first].q;
        for(last=first+1;last<query.size() && query[last].q==q;++last){}
        std::vector<Score> stash((last-first)*2);
        for(int arm=0;arm<2;++arm) {
            int profile=arm?controls[q]:q;
            if(profile<0 || profile>=nq)throw std::runtime_error("invalid control");
            edges.clear();touched.clear();
            for(int j=hist_offsets[profile];j<hist_offsets[profile+1];++j){
                auto h=history[j];
                int degree=offsets[h.term+1]-offsets[h.term];
                float weight=1.f/std::sqrt(1.f+degree)/std::sqrt(1.f+h.age/24.f);
                for(int k=offsets[h.term];k<offsets[h.term+1];++k) {
                    auto v=visits[k]; int prior=head[v.doc];
                    if(prior<0)touched.push_back(v.doc);
                    head[v.doc]=int(edges.size());
                    edges.push_back({h.term,v.code&255,prior,weight});
                }
            }
            for(size_t j=first;j<last;++j) {
                int t=query[j].term;
                auto &s=stash[(j-first)*2+arm];
                if(t<0)continue;
                s.degree=offsets[t+1]-offsets[t];
                for(int k=offsets[t];k<offsets[t+1];++k) {
                    auto candidate=visits[k];
                    float best=0,near=0,rotate=0,next=0;
                    const int age=candidate.code&255, base=position_start[candidate.doc];
                    for(int e=head[candidate.doc];e>=0;e=edges[e].next) {
                        const auto &hist=edges[e];
                        if(t==hist.term)continue;
                        best=std::max(best,hist.weight);
                        int d=hist.age-age;
                        if(std::abs(d)<=12)near=std::max(near,hist.weight);
                        if(d>0 && d<=12)next=std::max(next,hist.weight);
                        if(std::abs(shuffled_pos[base+hist.age]-shuffled_pos[base+age])<=12)
                            rotate=std::max(rotate,hist.weight);
                    }
                    if(best>0) {
                        ++s.witnesses;s.strength+=best;s.nearby+=near;s.shuffled+=rotate;
                        s.next+=next; if(candidate.code>=256)s.target_type+=best;
                    }
                }
                if(!arm && s.witnesses>0)++supported;
            }
            for(int d:touched)head[d]=-1;
        }
        out.write(reinterpret_cast<char*>(stash.data()),stash.size()*sizeof(Score));
    }
    if(!out)throw std::runtime_error("score write failed");
    std::cout<<"candidate rows with exact co-visits "<<supported<<" / "<<query.size()<<"\n";
}
