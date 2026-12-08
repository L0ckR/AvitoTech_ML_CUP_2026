#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
namespace fs=std::filesystem;

struct Posting { int term,doc,field; };
struct History { int q,term,age; };
struct Query { int q,term; };
struct Duel { int term,doc,rival,rival_node,expected,flags; };
struct Edge { int doc,age; };
struct Best {
    array<int,3> id{-1,-1,-1};
    array<float,3> value{};
    void add(int item,float weight){
        for(int j=0;j<3;j++)if(weight>value[j]){
            for(int k=2;k>j;k--){id[k]=id[k-1];value[k]=value[k-1];}
            id[j]=item;value[j]=weight;return;
        }
    }
    float excluding(int first,int second)const {
        for(int j=0;j<3;j++)if(id[j]>=0 && id[j]!=first && id[j]!=second)return value[j];
        return 0.f;
    }
};
struct Result {
    float opportunities=0.f,wins=0.f,losses=0.f,sham_wins=0.f,expected=0.f;
    float weighted=0.f,real_residual=0.f,sham_residual=0.f,weighted_losses=0.f;
    void add(const Duel &d,float salience){
        float y=d.flags&1, fake=(d.flags>>1)&1, expected_win=d.expected/1000000.f;
        opportunities+=1; wins+=y; losses+=1-y; sham_wins+=fake; expected+=expected_win; weighted+=salience;
        real_residual+=salience*(y-expected_win);sham_residual+=salience*(fake-expected_win);weighted_losses+=salience*(1-y);
    }
};
template<class T>vector<T> read_table(fs::path path){
    auto bytes=fs::file_size(path);
    if(bytes%sizeof(T))throw runtime_error(path.string());
    vector<T> tab(bytes/sizeof(T));ifstream input(path,ios::binary);
    if(bytes&&!input.read(reinterpret_cast<char*>(tab.data()),bytes))throw runtime_error(path.string());return tab;
}
int main(int argc,char**argv){
    if(argc!=3)throw runtime_error("need existing exact index and explicit-comparison folder");
    fs::path index=argv[1],work=argv[2];
    auto q=read_table<Query>(index/"query.bin");
    auto h=read_table<History>(index/"history.bin");
    auto size=read_table<int>(index/"length.bin");
    auto postings=read_table<Posting>(index/"postings.bin");
    auto duels=read_table<Duel>(work/"source.bin");auto node=read_table<int>(work/"query-nodes.bin");
    if(node.size()!=q.size())throw runtime_error("query features changed");
    int terms=0;
    for(auto &p:postings)terms=max(terms,p.term+1);
    for(auto &z:duels)terms=max(terms,z.term+1);
    for(auto &v:q)terms=max(terms,v.term+1);
    for(auto &v:h)terms=max(terms,v.term+1);
    vector<int> hp(terms+1),xp(terms+1);
    for(auto &v:postings)++hp[v.term+1];for(auto &v:duels)++xp[v.term+1];
    for(int i=0;i<terms;i++){hp[i+1]+=hp[i];xp[i+1]+=xp[i];}
    vector<Edge> edge(postings.size());
    {auto at=hp;for(auto &v:postings)edge[at[v.term]++]={v.doc,v.field&255};}
    postings.clear();postings.shrink_to_fit();
    vector<Best> contacts(size.size());
    vector<int> touched,nodes(64*54,0),listed(terms,-1);
    ofstream out(work/"evidence.bin",ios::binary);
    size_t hi=0;unsigned long long evidence=0,menu=0,exact=0;
    for(size_t a=0,b;a<q.size();a=b){
        int feed=q[a].q;for(b=a+1;b<q.size()&&q[b].q==feed;++b){}
        fill(nodes.begin(),nodes.end(),0);
        for(size_t j=a;j<b;j++){if(node[j]>=0)++nodes.at(node[j]);if(q[j].term>=0)listed[q[j].term]=feed;}
        touched.clear();
        while(hi<h.size()&&h[hi].q==feed){auto z=h[hi++];int frequency=hp[z.term+1]-hp[z.term];
            float recency=1.f/sqrtf((1.f+frequency)*(1.f+z.age/24.f));
            for(int ix=hp[z.term];ix<hp[z.term+1];++ix){
                auto e=edge[ix];auto &best=contacts[e.doc];
                if(best.id[0]<0)touched.push_back(e.doc);
                best.add(z.term,recency/sqrtf(1.f+e.age/64.f));
            }
        }
        for(size_t j=a;j<b;j++){
            array<Result,3> outrow{};int term=q[j].term;
            if(term>=0)for(int p=xp[term];p<xp[term+1];p++){
                const auto &d=duels[p];if(d.term!=term)throw runtime_error("unsorted duels");
                float salience=contacts[d.doc].excluding(term,d.rival);
                if(salience==0)continue;
                outrow[0].add(d,salience);++evidence;
                if(d.rival_node>=0 && nodes.at(d.rival_node)>(node[j]==d.rival_node)){
                    outrow[1].add(d,salience);++menu;
                }
                if(d.rival>=0 && listed[d.rival]==feed){outrow[2].add(d,salience);++exact;}
            }
            out.write(reinterpret_cast<char*>(outrow.data()),sizeof(outrow));
        }
        for(int doc:touched)contacts[doc]=Best{};
    }
    if(hi!=h.size()||!out)throw runtime_error("incomplete query scoring");
    cout<<q.size()<<" rows; anchored duels "<<evidence<<" same competitor type "<<menu<<" same competitor ID "<<exact<<"\n";
}
