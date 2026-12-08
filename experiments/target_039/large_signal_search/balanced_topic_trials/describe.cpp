#include "../analog_witness/common.hpp"
#include <unordered_map>

struct Cand {int ix,node;float f[5];};
struct History {int ix,cat,node,type,source;};
struct Size {int n,h,sham;};
struct Duel {int q,a,b;};
constexpr int S=18,P=28,J=12;
// Step II represents each theme using the whole offered slate without the source position.
struct Summary{
    int count=0;std::array<float,S> common{};
    std::array<std::array<float,P>,2> personal{};
};
inline float cosine(const Vec &a,const Vec &b,int na,int nb){
    return na&&nb?float(dot(a,b)/std::sqrt(double(na)*nb)):0.f;
}
std::array<float,J> sequence(const History *h,int n,int a,int b){
    std::array<float,J> z{};
    int prev=-1,idx=-1,runa=0;bool first=true;int streak=0;
    for(int j=0;j<n;++j){
        if(h[j].node!=a&&h[j].node!=b)continue;
        int cur=h[j].node;int bit=(cur==a?1:-1);
        if(first){z[0]=bit;z[1]=bit/std::sqrt(1.f+j);first=false;}
        if(streak==0||z[0]==bit){if(prev<0||prev==cur){if(streak>=0)++streak;}else streak=-1;}
        else streak=-1;
        if(streak>0)z[2]=bit*std::log1p(streak);
        if(cur!=prev){if(cur==a)++runa;
            if(prev>=0){++z[3];z[4]+=bit/std::sqrt(1.f+idx);if(j-idx<=4)z[5]+=bit;}
        }
        z[6]+=bit/(1.f+j*.08f);z[7]+=bit*(h[j].type!=1)/std::sqrt(1.f+j);
        z[8]+=bit*(h[j].source==1)/std::sqrt(1.f+j);z[9]+=bit*(j<12);
        z[10]+=bit*(j>=12&&j<48);prev=cur;idx=j;
    }
    z[11]=std::log1p(runa);return z;
}
int main(int argc,char**argv){
    if(argc!=4)throw std::runtime_error("directory vectors threads");
    omp_set_num_threads(std::stoi(argv[3]));fs::path root=argv[1];
    Data<Cand> c(root/"items.bin");Data<History> h(root/"history.bin");
    Data<Size> m(root/"meta.bin");Data<Vec> u(root/"user.bin"),vec(argv[2]);Data<Duel> pairs(root/"pairs.bin");
    std::vector<int> cp(m.n+1),hp(m.n+1),pp(m.n+1);
    for(size_t j=0;j<m.n;++j){cp[j+1]=cp[j]+m[j].n;hp[j+1]=hp[j]+m[j].h;}
    for(size_t j=0;j<pairs.n;++j)++pp[pairs[j].q+1];
    std::partial_sum(pp.begin(),pp.end(),pp.begin());if(cp.back()!=int(c.n)||hp.back()!=int(h.n)||u.n!=m.n)throw std::runtime_error("layout");
    struct Record {std::array<float,S> s;std::array<std::array<float,P+J>,2> p;};
    std::vector<std::array<Record,2>> output(pairs.n);
    #pragma omp parallel for schedule(dynamic,24)
    for(int q=0;q<int(m.n);++q){
        if(pp[q]==pp[q+1])continue;
        std::unordered_map<int,Summary> groups;std::array<int,54> cats{};
        for(int j=pp[q];j<pp[q+1];++j){groups[pairs[j].a];groups[pairs[j].b];}
        for(int j=cp[q];j<cp[q+1];++j){
            auto &v=c[j];if(v.node<0)continue;++cats[v.node/64];
            auto it=groups.find(v.node);if(it==groups.end())continue;
            auto &x=it->second;++x.count;
            for(int k=0;k<5;++k){x.common[k]+=v.f[k];x.common[5+k]=std::max(x.common[5+k],v.f[k]);}
        }
        for(auto &[node,x]:groups){
            if(!x.count)throw std::runtime_error("topic absent");
            for(int k=0;k<5;++k)x.common[k]/=x.count;
            x.common[10]=std::log1p(x.count);x.common[11]=float(x.count)/m[q].n;
            x.common[12]=float(x.count)/cats[node/64];x.common[13]=std::log1p(cats[node/64]);
            x.common[14]=std::log1p(m[q].n);x.common[15]=node/64;x.common[16]=node%64;
            x.common[17]=float(cats[node/64])/m[q].n;
        }
        for(int arm=0;arm<2;++arm){
            int donor=arm?m[q].sham:q;if(donor<0)continue;
            auto raw=&h.p[hp[donor]];int nh=m[donor].h;
            constexpr int N=48;std::array<int,N> norms{};int nu=dot(u[donor],u[donor]);
            for(int j=0;j<std::min(N,nh);++j)if(raw[j].ix>=0)norms[j]=dot(vec[raw[j].ix],vec[raw[j].ix]);
            for(auto &[node,x]:groups){
                auto &z=x.personal[arm];int exact=0,cat=0;int last=512,clast=512;
                for(int j=0;j<nh;++j){
                    auto &e=raw[j];if(e.cat==node/64){++cat;clast=std::min(clast,j);}
                    if(e.node!=node)continue;
                    ++exact;last=std::min(last,j);z[3]+=(j<4);z[4]+=(j<16);z[5]+=(j<64);
                    z[6]+=(e.type!=1)/std::sqrt(1.f+j);z[7]+=(e.source==1)/std::sqrt(1.f+j);
                    z[8]+=1/std::sqrt(1.f+j);
                }
                z[0]=std::log1p(exact);z[1]=1/std::sqrt(1.f+last);z[2]=std::log1p(cat);
                z[9]=1/std::sqrt(1.f+clast);z[10]=float(exact)/std::max(1,cat);z[11]=std::log1p(nh);
            }
            for(int j=cp[q];j<cp[q+1];++j){
                auto &v=c[j];auto it=groups.find(v.node);if(it==groups.end()||v.ix<0)continue;
                auto &x=it->second;auto &z=x.personal[arm];int nv=dot(vec[v.ix],vec[v.ix]);
                float cs=cosine(u[donor],vec[v.ix],nu,nv);z[12]+=cs;z[13]=std::max(z[13],cs);
                std::array<float,6> best{};
                for(int k=0;k<std::min(N,nh);++k){
                    if(!norms[k])continue;const auto &e=raw[k];float g=cosine(vec[e.ix],vec[v.ix],norms[k],nv);
                    for(int w=0;w<3;++w)if(k<(w==0?4:w==1?16:48))best[w]=std::max(best[w],g);
                    if(e.node==v.node)best[3]=std::max(best[3],g);
                    if(e.node!=v.node)best[4]=std::max(best[4],g);
                    if(e.type!=1)best[5]=std::max(best[5],g);
                }
                for(int k=0;k<6;++k){z[14+k]+=best[k];z[20+k]=std::max(z[20+k],best[k]);}
                z[26]+=(best[2]>.9f);z[27]+=cs*best[2];
            }
            for(auto &[node,x]:groups){auto &z=x.personal[arm];z[12]/=x.count;for(int k=14;k<20;++k)z[k]/=x.count;z[26]/=x.count;z[27]/=x.count;}
        }
        for(int j=pp[q];j<pp[q+1];++j)for(int side=0;side<2;++side){
            int a=side?pairs[j].b:pairs[j].a,b=side?pairs[j].a:pairs[j].b;
            auto &r=output[j][side];auto &x=groups.at(a);r.s=x.common;
            for(int arm=0;arm<2;++arm){
                int d=arm?m[q].sham:q;if(d<0)continue;
                std::copy(x.personal[arm].begin(),x.personal[arm].end(),r.p[arm].begin());
                auto zz=sequence(&h.p[hp[d]],m[d].h,a,b);
                std::copy(zz.begin(),zz.end(),r.p[arm].begin()+P);
            }
        }
    }
    std::ofstream out(root/"duels.bin",std::ios::binary);out.write((char*)output.data(),output.size()*sizeof(output[0]));if(!out)throw std::runtime_error("write");
    std::cout<<"described "<<pairs.n<<" duels in "<<m.n<<" feeds\n";
}
