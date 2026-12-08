#include "../analog_witness/common.hpp"
#include <unordered_map>
struct Pair {int query,a,b,hits;};
struct Bridge {int left=0;int doc=-1;int second=-1;};
struct Out {float audience=0,right_users=0,unique=0,paths=0,discounted=0,distinct_pairs=0,rare=0;};
constexpr int K=32;
int main(int argc,char**argv){
    if(argc!=6)throw std::runtime_error("args: arrival_bank query index output threads");
    fs::path bank=argv[1],query=argv[2],idx=argv[3],save=argv[4];
    omp_set_num_threads(std::stoi(argv[5]));
    Data<Item> seq(bank/"seq.bin"),candidate(query/"candidate.bin");
    Data<int> rawhist(query/"history.bin"),ptr(idx/"indptr.bin"),post(idx/"docs.bin");
    Data<Doc> docs(bank/"docs.bin");Data<Meta> m(query/"counts.bin");Data<Pair> near(idx/"neighbors.bin");
    Data<int> term(save/"term.bin");
    if(near.n!=m.n*K||term.n!=candidate.n)throw std::runtime_error("bad rows");
    int maxid=0;for(size_t j=0;j<seq.n;j++)maxid=std::max(maxid,seq[j].id);
    std::vector<int> degree(maxid+1);
    for(size_t j=0;j<seq.n;j++)++degree[seq[j].id];
    std::vector<int> hp(m.n+1),cp(m.n+1);
    for(size_t j=0;j<m.n;++j){hp[j+1]=hp[j]+m[j].h;cp[j+1]=cp[j]+m[j].c;}
    if(cp.back()!=int(candidate.n)||hp.back()!=int(rawhist.n))throw std::runtime_error("offsets");
    std::vector<std::array<Out,2>> scores(candidate.n);
    #pragma omp parallel for schedule(dynamic,8)
    for(int q=0;q<int(m.n);++q) {
        std::unordered_set<int> excluded;
        for(int j=cp[q];j<cp[q+1];++j)excluded.insert(candidate[j].id);
        for(int j=hp[q];j<hp[q+1];++j)excluded.insert(rawhist[j]);
        for(int arm=0;arm<2;++arm){
            std::unordered_map<int,Bridge> table;table.reserve(K*180);
            std::unordered_set<int> leftset;
            for(int h=0;h<K;++h){
                auto p=near[q*K+h];if(p.a<0)continue;int d=arm?p.b:p.a;
                auto user=docs[d];if(user.uid==m[q].uid)continue;
                leftset.insert(d);
                for(int j=user.offset;j<user.offset+user.n;++j) {
                    int id=seq[j].id;if(excluded.count(id))continue;
                    auto &v=table[id];++v.left;
                    if(v.doc<0)v.doc=d;else if(v.second<0)v.second=d;
                }
            }
            for(int j=cp[q];j<cp[q+1];++j){
                int t=term[j];if(t<0)continue;
                int n=ptr[t+1]-ptr[t];if(!n)continue;
                int limit=std::min(n,64);auto &s=scores[j][arm];
                double offset=((uint32_t(candidate[j].id)*2654435761u)%1009)/1009.;
                std::unordered_set<int> seen;
                int left0=-1;bool distinct_left=false;
                for(int k=0;k<limit;++k){
                    int doc=post[ptr[t]+int((k+offset)*n/limit)];
                    auto u=docs[doc];if(u.uid==m[q].uid)continue;++s.audience;
                    bool linked=false;const bool is_left=leftset.count(doc)>0;
                    for(int h=u.offset;h<u.offset+u.n;++h) {
                        int id=seq[h].id;
                        auto hit=table.find(id);if(hit==table.end())continue;
                        const auto &v=hit->second;
                        // Count distinct left/right buyers exactly, including the case of >2 left users.
                        if(v.left==1 && v.doc==doc)continue;
                        // When the right user is one of the selected left users, it is a member
                        // for every ID in their stored sequence, so it contributes one self path.
                        int ways=v.left-int(is_left);if(ways<=0)continue;
                        linked=true;s.paths+=ways;
                        if(seen.insert(id).second){++s.unique;s.discounted+=1.f/std::sqrt(float(degree[id]));s.rare+=degree[id]<=12;}
                        int representative=(v.doc==doc?v.second:v.doc);
                        if(left0<0)left0=representative;
                        if(representative!=left0 || ways>=2)distinct_left=true;
                    }
                    if(linked)++s.right_users;
                }
                s.distinct_pairs=(s.right_users>=2 && distinct_left);
            }
        }
    }
    std::ofstream outf(save/"paths.bin",std::ios::binary);outf.write((char*)scores.data(),scores.size()*sizeof(scores[0]));
    if(!outf)throw std::runtime_error("write");
    std::cout<<"scored rows "<<scores.size()<<"\n";
}
