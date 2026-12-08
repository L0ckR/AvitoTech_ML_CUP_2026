#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
template<class T> std::vector<T> read(const fs::path &path){
    auto bytes=fs::file_size(path);if(bytes%sizeof(T))throw std::runtime_error("invalid input length");
    std::vector<T> z(bytes/sizeof(T));std::ifstream s(path,std::ios::binary);s.read((char*)z.data(),bytes);
    if(!s)throw std::runtime_error("read failed");return z;
}
struct Mark{
    int q=-1,term1=-1,term2=-1,s1=-1,s2=-1;
    void add(int query,int h,int doc){
        if(q!=query){q=query;term1=h;term2=-1;s1=doc;s2=-1;}
        else if(term1!=h && term2<0){term2=h;s2=doc;}
    }
    int source(int query,int term)const{
        if(q!=query)return -1;
        if(term1!=term)return s1;
        return s2;
    }
};
struct Evidence {int direct_extra=-1,anchor_doc=-1,candidate_doc=-1,anchor_term=-1;};
int main(int argc,char** argv){
    if(argc!=3)throw std::runtime_error("bank queries");
    fs::path bank=argv[1],query=argv[2];
    auto offsets=read<int64_t>(bank/"ptr.bin");auto docs=read<int32_t>(bank/"docs.bin");
    auto user=read<int32_t>(bank/"user.bin"),fake=read<int32_t>(bank/"fake.bin"),extra=read<int32_t>(bank/"extra.bin"),good=read<int32_t>(bank/"strict.bin");
    auto ho=read<int64_t>(query/"ho.bin"),co=read<int64_t>(query/"co.bin");auto hist=read<int32_t>(query/"h.bin"),items=read<int32_t>(query/"c.bin"),excluded=read<int32_t>(query/"exclude.bin");
    if(ho.size()!=co.size()||ho.size()!=excluded.size()+1||ho.back()!=int64_t(hist.size())||co.back()!=int64_t(items.size())||offsets.back()!=int64_t(docs.size()))throw std::runtime_error("invalid CSR");
    int people=*std::max_element(user.begin(),user.end())+1;
    std::vector<Mark> distinct(user.size()),real(people),shuffled(people);
    std::vector<std::array<uint8_t,4>> flags(items.size(),{0,0,0,0});std::vector<Evidence> witness(items.size());
    std::vector<int> state(people),fake_state(people),active,pseudo;
    std::vector<std::array<int32_t,4>> extra_people(items.size(),{0,0,0,0});
    for(int q=0;q<int(excluded.size());++q){
        int self=excluded[q];
        for(auto j=ho[q];j<ho[q+1];++j){
            auto h=hist[j];if(h<0)continue;
            for(auto k=offsets[h];k<offsets[h+1];++k){
                auto d=docs[k];if(user[d]==self)continue;
                distinct[d].add(q,h,d);
                if(good[d]){real[user[d]].add(q,h,d);shuffled[fake[d]].add(q,h,d);}
            }
        }
        for(auto j=co[q];j<co[q+1];++j){
            auto term=items[j];if(term<0)continue;
            for(auto k=offsets[term];k<offsets[term+1];++k){
                int d=docs[k];if(user[d]==self)continue;
                auto uid=user[d],fuid=fake[d];bool seen=distinct[d].source(q,term)>=0;
                if(!state[uid]){active.push_back(uid);state[uid]=8;}
                if(!fake_state[fuid]){pseudo.push_back(fuid);fake_state[fuid]=8;}
                if(seen){
                    state[uid]|=(extra[d]?2:1);
                    if(good[d])fake_state[fuid]|=1;
                    flags[j][0]=1;
                    if(extra[d]){flags[j][1]=1;witness[j].direct_extra=d;}
                }
                if(good[d]){
                    auto &m=real[user[d]];auto anchor=m.source(q,term);
                    if(anchor>=0){
                        flags[j][2]=1;
                        state[uid]|=4;
                        if(anchor!=d){
                            witness[j].anchor_doc=anchor;witness[j].candidate_doc=d;witness[j].anchor_term=(m.term1!=term?m.term1:m.term2);
                        }
                    }
                    if(shuffled[fake[d]].source(q,term)>=0){flags[j][3]=1;fake_state[fuid]|=4;}
                }
            }
            for(auto a:active){
                int s=state[a];
                extra_people[j][0]+=((s&3)==2);
                extra_people[j][1]+=((s&7)==4);
                extra_people[j][2]+=((s&3)==3);
                state[a]=0;
            }
            for(auto a:pseudo){extra_people[j][3]+=((fake_state[a]&5)==4);fake_state[a]=0;}
            active.clear();pseudo.clear();
        }
    }
    std::ofstream a(query/"flags.bin",std::ios::binary),b(query/"proof.bin",std::ios::binary);
    a.write((char*)flags.data(),sizeof(flags[0])*flags.size());b.write((char*)witness.data(),sizeof(Evidence)*witness.size());
    std::ofstream c(query/"person-counts.bin",std::ios::binary);
    c.write((char*)extra_people.data(),sizeof(extra_people[0])*extra_people.size());
    if(!a||!b||!c)throw std::runtime_error("write failed");
}
