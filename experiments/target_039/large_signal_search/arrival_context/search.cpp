#include "../analog_witness/common.hpp"
struct Marginal {float eligible=0,hit=0,near=0,strict=0,cos=0;};
struct Scores {float visits=0; Marginal before,prior,far,prior_after,after;};
static void add(Marginal &x,float val) {
    if(val< -1.5f)return;
    ++x.eligible;x.hit+=(val>=.95f);x.near+=(val>=.90f);x.strict+=(val>=.985f);x.cos+=val;
}
int main(int argc,char**argv) {
    if(argc!=9)throw std::runtime_error("args: bank query original_query csr train_vec query_vec threads output");
    fs::path bank=argv[1],qroot=argv[2],oldq=argv[3],idx=argv[4],outroot=argv[8];
    omp_set_num_threads(std::stoi(argv[7]));
    Data<Item> seq(bank/"seq.bin"),candidate(oldq/"candidate.bin"),hist(qroot/"vectors.bin");
    Data<Doc> docs(bank/"docs.bin");Data<Meta> info(oldq/"counts.bin");
    Data<int> ptr(idx/"indptr.bin"),posts(idx/"docs.bin"),term(qroot/"term.bin");
    Data<Vec> trainv(argv[5]),qv(argv[6]);
    std::vector<int> cf(info.n+1),hf(info.n+1);
    for(size_t j=0;j<info.n;++j){cf[j+1]=cf[j]+info[j].c;hf[j+1]=hf[j]+info[j].h;}
    if(cf.back()!=int(term.n)||term.n!=candidate.n||hf.back()!=int(hist.n)||ptr[ptr.n-1]!=int(posts.n))throw std::runtime_error("bad sizes");
    std::vector<Scores> results(candidate.n);
    long long checks=0;
    #pragma omp parallel for schedule(dynamic,16) reduction(+:checks)
    for(int q=0;q<int(info.n);++q) {
        std::unordered_set<int> blocked;
        std::array<std::vector<std::pair<int,float>>,54> inquiry;
        for(int j=cf[q];j<cf[q+1];++j)blocked.insert(candidate[j].id);
        for(int j=hf[q];j<hf[q+1];++j) {
            auto h=hist[j];blocked.insert(h.id);
            if(j-hf[q]>=24||h.cat<0||h.cat>=54||h.ix<0)continue;
            int sq=dot(qv[h.ix],qv[h.ix]);
            if(sq>0)inquiry[h.cat].push_back({h.ix,1.f/std::sqrt(float(sq))});
        }
        auto sim=[&](const Item& e){
            if(e.ix<0 || e.cat<0 || e.cat>=54||inquiry[e.cat].empty()||blocked.count(e.id))return -2.f;
            auto &v=trainv[e.ix];int sq=dot(v,v);if(sq==0)return -2.f;
            float inv=1.f/std::sqrt(float(sq)),best=-2;
            for(auto &it:inquiry[e.cat])best=std::max(best,dot(v,qv[it.first])*it.second*inv);
            return best;
        };
        for(int j=cf[q];j<cf[q+1];++j){
            int t=term[j];if(t<0)continue;
            int size=ptr[t+1]-ptr[t];if(!size)continue;
            auto &out=results[j];int limit=std::min(size,24);
            // Equal-probability systematic subsampling with a candidate-specific fixed offset.
            double offset=((uint32_t(candidate[j].id)*2654435761u)%1009)/1009.;
            for(int v=0;v<limit;++v) {
                int pos=ptr[t]+int((v+offset)*size/limit);
                auto d=docs[posts[pos]];
                if(d.uid==info[q].uid)continue;
                int k=0;while(k<d.n && seq[d.offset+k].id!=candidate[j].id)++k;
                if(k==d.n)continue;
                ++checks;++out.visits;
                // History is newest first. Select equally many distinct eligible earlier events for the time contrast.
                std::array<float,32> a;std::array<float,16> after;
                int na=0,nb=0;
                for(int u=k+1;u<d.n&&na<32;++u){
                    auto &event=seq[d.offset+u];
                    if(blocked.count(event.id)||event.ix<0)continue;
                    a[na++]=sim(event);
                }
                for(int u=k-1;u>=0&&nb<16;--u){
                    auto &event=seq[d.offset+u];
                    if(blocked.count(event.id)||event.ix<0)continue;
                    after[nb++]=sim(event);
                }
                auto peak=[](auto first,int n){return n?*std::max_element(first,first+n):-2.f;};
                add(out.before,peak(a.begin(),std::min(na,16)));
                int nf=std::min(16,std::max(0,na-16));
                float actual=peak(a.begin(),nf),sham=peak(a.begin()+16,nf);
                if(nf){add(out.prior,std::max(actual,-1.f));add(out.far,std::max(sham,-1.f));}
                nf=std::min(na,nb);actual=peak(a.begin(),nf);sham=peak(after.begin(),nf);
                if(nf){add(out.prior_after,std::max(actual,-1.f));add(out.after,std::max(sham,-1.f));}
            }
        }
    }
    std::ofstream outf(outroot/"scores.bin",std::ios::binary);
    outf.write((char*)results.data(),results.size()*sizeof(Scores));
    if(!outf)throw std::runtime_error("score write failed");
    std::cout<<"observed candidate visits under limit "<<checks<<", rows "<<results.size()<<"\n";
}
