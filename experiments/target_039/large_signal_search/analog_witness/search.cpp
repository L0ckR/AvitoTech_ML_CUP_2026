// Compare each offered item with all same-category interactions of its selected earlier neighbours.
#include "common.hpp"
struct Features {float donors=0,options=0,best=0,hit95=0,hit985=0,cos95=0,hit90=0,multi95=0;};
struct Audit {int query,doc,control,hits;};
constexpr int K=32;
int main(int argc,char** argv) {
    if(argc!=7)throw std::runtime_error("arguments: bank query index training_vectors query_vectors threads");
    fs::path bank=argv[1],query=argv[2],idx=argv[3];omp_set_num_threads(std::stoi(argv[6]));
    Data<Item> events(bank/"events.bin"),c(query/"candidate.bin");
    Data<Doc> docs(bank/"docs.bin");Data<Match> mapping(bank/"match.bin");Data<Meta> meta(query/"counts.bin");
    Data<int> history(query/"history.bin"),ht(query/"hterm.bin"),ptr(idx/"indptr.bin"),post(idx/"docs.bin");
    Data<Vec> trainv(argv[4]),queryv(argv[5]);
    if(docs.n!=mapping.n || ptr[ptr.n-1]!=int(post.n))throw std::runtime_error("mismatch");
    std::vector<int> ch(meta.n+1),hh(meta.n+1);
    for(size_t q=0;q<meta.n;++q){ch[q+1]=ch[q]+meta[q].c;hh[q+1]=hh[q]+meta[q].h;}
    if(ch.back()!=int(c.n)||hh.back()!=int(ht.n)||ht.n!=history.n)throw std::runtime_error("bad offsets");
    // Validate every input vector index and document offset before the threaded computation.
    for(size_t d=0;d<docs.n;d++)if(docs[d].n && (docs[d].offset<0 || docs[d].offset+docs[d].n>int(events.n)))throw std::runtime_error("invalid doc");
    for(size_t j=0;j<events.n;j++)if(events[j].ix<0 || events[j].ix>=int(trainv.n))throw std::runtime_error("bad train index");
    for(size_t j=0;j<c.n;j++)if(c[j].ix>=int(queryv.n))throw std::runtime_error("bad query index");
    std::vector<std::array<Features,2>> answer(c.n);
    std::vector<std::array<Audit,K>> log(meta.n);
    #pragma omp parallel
    {
        std::vector<int> mark(docs.n,-1),counts(docs.n);std::vector<float> weight(docs.n);
        std::vector<Acc> neighbours;std::vector<float> best;
        #pragma omp for schedule(dynamic,8)
        for(int q=0;q<int(meta.n);++q) {
            neighbours.clear();std::unordered_set<int> forbidden;
            std::array<std::vector<int>,54> bycat;
            std::vector<float> qnorm(meta[q].c,0);
            for(int j=ch[q];j<ch[q+1];++j) {
                forbidden.insert(c[j].id);
                if(c[j].ix<0 || c[j].cat<0 || c[j].cat>=54)continue;
                auto &v=queryv[c[j].ix];auto norm=dot(v,v);
                if(norm){qnorm[j-ch[q]]=1.f/std::sqrt(float(norm));bycat[c[j].cat].push_back(j);}
            }
            for(int j=hh[q];j<hh[q+1];++j) {
                int t=ht[j];forbidden.insert(history[j]);
                int degree=ptr[t+1]-ptr[t];
                float w=1.f/std::sqrt(1.f+degree)/std::sqrt(1.f+(j-hh[q])/48.f);
                for(int pos=ptr[t];pos<ptr[t+1];++pos){
                    int doc=post[pos];
                    if(docs[doc].uid==meta[q].uid || docs[doc].n==0)continue;
                    if(mark[doc]!=q){mark[doc]=q;counts[doc]=0;weight[doc]=0;neighbours.push_back({doc,0,0});}
                    ++counts[doc];weight[doc]+=w;
                }
            }
            for(auto &v:neighbours){v.count=counts[v.doc];v.weight=weight[v.doc];}
            auto cmp=[](const Acc&a,const Acc&b){
                if(a.count!=b.count)return a.count>b.count;
                if(a.weight!=b.weight)return a.weight>b.weight;
                return a.doc<b.doc;
            };
            const int keep=std::min(int(neighbours.size()),K);
            std::partial_sort(neighbours.begin(),neighbours.begin()+keep,neighbours.end(),cmp);
            std::unordered_set<int> used;
            for(auto &row:log[q])row={q,-1,-1,0};
            for(int j=0;j<keep;++j){
                int own=neighbours[j].doc,alt=-1,matching=mapping[own].inv;
                for(int hop=1;hop<=128 && alt<0;++hop)for(auto sign:{1,-1}){
                    int k=matching+hop*sign;if(k<0||k>=int(docs.n))continue;
                    int t=mapping[k].order;
                    if(mark[t]==q||docs[t].uid==meta[q].uid||used.count(t)||!docs[t].n)continue;
                    if(mapping[t].cat1!=mapping[own].cat1 || mapping[t].cat2!=mapping[own].cat2)continue;
                    alt=t;break;
                }
                if(alt<0)continue;
                used.insert(alt);
                log[q][j]={q,own,alt,neighbours[j].count};
                for(int arm=0;arm<2;++arm){
                    auto d=docs[arm?alt:own];best.assign(meta[q].c,-2);
                    std::array<int,54> ncat{};
                    for(int a=d.offset;a<d.offset+d.n;++a){
                        auto &v=events[a];
                        if(bycat[v.cat].empty()||forbidden.count(v.id))continue;
                        auto &b=trainv[v.ix];int norm=dot(b,b);if(!norm)continue;
                        ++ncat[v.cat];float inv=1.f/std::sqrt(float(norm));
                        for(auto k:bycat[v.cat]){
                            float cos=dot(queryv[c[k].ix],b)*inv*qnorm[k-ch[q]];
                            best[k-ch[q]]=std::max(best[k-ch[q]],cos);
                        }
                    }
                    for(int k=ch[q];k<ch[q+1];++k){
                        float b=best[k-ch[q]];if(b< -1.5f)continue;
                        auto &s=answer[k][arm];
                        ++s.donors;s.options+=ncat[c[k].cat];s.best=std::max(s.best,b);s.hit95+=b>=.95f;
                        s.hit985+=b>=.985f;s.hit90+=b>=.90f;s.cos95+=std::max(0.f,b-.95f);
                        s.multi95+=(b>=.95f && neighbours[j].count>=2);
                    }
                }
            }
        }
    }
    std::ofstream out(idx/"scores.bin",std::ios::binary),audit(idx/"neighbors.bin",std::ios::binary);
    out.write((char*)answer.data(),answer.size()*sizeof(answer[0]));audit.write((char*)log.data(),log.size()*sizeof(log[0]));
    if(!out||!audit)throw std::runtime_error("write");
    std::cout<<"queries "<<meta.n<<" candidates "<<answer.size()<<"\n";
}
