#include "../analog_witness/common.hpp"
#include <unordered_map>

struct History {int id,ix,cat,type,source,age,repeat;};
struct Edge {int h,age;};
struct MatchStats {int count=0;int gap=999;int forward=0;};
struct Row {std::array<float,29> value{};};

int main(int argc,char** argv) {
    if(argc!=6)throw std::runtime_error("bank query query_vectors output threads");
    fs::path bank=argv[1],query=argv[2];omp_set_num_threads(std::stoi(argv[5]));
    Data<Doc> people(bank/"docs.bin");Data<Item> seq(bank/"seq.bin"),items(query/"cand.bin");
    Data<Meta> meta(query/"counts.bin");Data<History> hist(query/"hist.bin");Data<Vec> vectors(argv[3]);
    std::vector<int> cp(meta.n+1),hp(meta.n+1);
    for(size_t j=0;j<meta.n;++j){cp[j+1]=cp[j]+meta[j].c;hp[j+1]=hp[j]+meta[j].h;}
    if(cp.back()!=int(items.n)||hp.back()!=int(hist.n))throw std::runtime_error("offsets");
    int maxid=0;
    for(size_t i=0;i<seq.n;++i)maxid=std::max(maxid,seq[i].id);
    std::vector<int> offsets(maxid+2);
    for(size_t i=0;i<seq.n;++i)++offsets[seq[i].id+1];
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    std::vector<int> cursor(offsets);std::vector<uint32_t> posting(seq.n);
    for(int d=0;d<int(people.n);++d) {
        auto buyer=people[d];if(buyer.n>256)throw std::runtime_error("overflow age");
        for(int j=0;j<buyer.n;++j) posting[cursor[seq[buyer.offset+j].id]++]=(uint32_t(d)<<8)|j;
    }
    cursor.clear();cursor.shrink_to_fit();
    std::vector<Row> result(items.n);
    #pragma omp parallel for schedule(dynamic,10)
    for(int q=0;q<int(meta.n);++q){
        const auto &m=meta[q];
        std::unordered_map<int,std::vector<Edge>> shared;
        std::vector<int> choices(m.h),deg(m.h);
        for(int j=0;j<m.h;++j){
            int id=hist[hp[q]+j].id;if(id<=0||id>maxid)continue;
            deg[j]=offsets[id+1]-offsets[id];
            for(int z=offsets[id];z<offsets[id+1];++z){
                auto entry=posting[z];int d=entry>>8;if(people[d].uid==m.uid)continue;
                shared[d].push_back({j,int(entry&255)});
            }
        }
        std::vector<std::unordered_map<int,MatchStats>> all(m.c);
        std::vector<std::vector<int>> userlists(m.c);
        std::unordered_map<int,int> donor_options;
        for(int j=0;j<m.c;++j){
            auto item=items[cp[q]+j];auto &x=result[cp[q]+j].value;
            if(item.id<=0||item.id>maxid)continue;
            x[0]=offsets[item.id+1]-offsets[item.id];
            for(int z=offsets[item.id];z<offsets[item.id+1];++z) {
                auto post=posting[z];int d=post>>8;
                auto it=shared.find(d);if(it==shared.end())continue;
                bool linked=false;
                for(auto e:it->second){
                    if(hist[hp[q]+e.h].id==item.id)continue;
                    auto &s=all[j][e.h];if(!s.count)++choices[e.h];
                    ++s.count;linked=true;int gap=e.age-int(post&255);
                    s.gap=std::min(s.gap,std::abs(gap));s.forward+=(gap>0&&gap<=12);
                }
                if(linked){userlists[j].push_back(d);++donor_options[d];}
            }
        }
        for(int j=0;j<m.c;++j){
            auto item=items[cp[q]+j];auto &x=result[cp[q]+j].value;
            x[1]=!all[j].empty();x[2]=all[j].size();x[3]=userlists[j].size();
            for(int d:userlists[j]){int opts=donor_options[d];x[4]+=1.f/opts;x[5]+=(opts==1);}
            for(auto const &[h,stat]:all[j]){
                auto event=hist[hp[q]+h];int n=stat.count;float exclusivity=1.f/choices[h];
                x[6]+=n;x[7]=std::max(x[7],float(n));x[8]+=exclusivity;
                x[9]+=(choices[h]==1);x[10]+=(n>=2);x[11]+=std::min(3,n)*exclusivity;
                float novelty=1.f/std::sqrt(1.f+deg[h]);float recency=1.f/std::sqrt(1.f+event.age);
                x[12]+=novelty*exclusivity;x[13]=std::max(x[13],novelty*exclusivity);
                x[14]+=recency*exclusivity;x[15]=std::max(x[15],recency*exclusivity);
                x[16]+=(event.cat==item.cat)*exclusivity;x[17]+=(event.source==1)*exclusivity;
                x[18]+=(event.repeat>1)*exclusivity;x[19]+=(event.type!=1)*exclusivity;
                x[20]+=(stat.gap<=3)*exclusivity;x[21]+=(stat.forward>0)*exclusivity;
                x[22]+=n*novelty*recency*exclusivity;
                if(event.ix>=0 && item.ix>=0){
                    auto &ev=vectors[event.ix];auto &iv=vectors[item.ix];
                    double denom=std::sqrt(double(dot(ev,ev))*dot(iv,iv));
                    double cos=denom?std::max(0.,dot(ev,iv)/denom):0.;
                    x[23]=std::max(x[23],float(cos));x[24]+=cos*exclusivity;
                    x[25]+=(cos>=.9)*exclusivity;x[26]+=(cos<.65)*exclusivity;
                }
            }
            x[27]=m.h;x[28]=m.c;
        }
    }
    std::ofstream out(argv[4],std::ios::binary);out.write((char*)result.data(),result.size()*sizeof(Row));
    if(!out)throw std::runtime_error("failed writing output");
    std::cout<<meta.n<<" feeds, "<<items.n<<" candidates\n";
}
