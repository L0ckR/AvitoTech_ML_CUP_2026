// Require both listing IDs in one donor snapshot, independently filter time, current owner and substituted profile owner.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fs=std::filesystem;
template<class T> std::vector<T> read(const fs::path &p) {
    std::ifstream in(p,std::ios::binary);
    auto bytes=fs::file_size(p);
    if(bytes%sizeof(T)) throw std::runtime_error("invalid width");
    std::vector<T> v(bytes/sizeof(T));
    if(bytes&&!in.read(reinterpret_cast<char*>(v.data()),bytes)) throw std::runtime_error("truncated input");
    return v;
}

int main(int argc,char**argv){
    if(argc!=3)throw std::runtime_error("expected common path and bank");
    fs::path p=argv[1],g=p/argv[2];
    auto docuid=read<int>(g/"doc_uid.bin"),dt=read<int>(g/"doc_ts.bin"),docs=read<int>(g/"docs.bin");
    auto user=read<int>(g/"quser.bin"),qt=read<int>(g/"qtime.bin"),control=read<int>(g/"control.bin");
    auto ptr=read<int64_t>(g/"ptr.bin"),ip=read<int64_t>(p/"qoff.bin"),hp=read<int64_t>(p/"hoff.bin");
    auto it=read<int>(p/"items.bin"),hi=read<int>(p/"history.bin");
    std::vector<std::array<uint8_t,4>> out(it.size());
    std::vector<int> seen(docuid.size(),-1),first(docuid.size(),-1);
    for(int q=0;q<int(user.size());++q)for(int arm=0;arm<2;++arm){
        int row=arm?control[q]:q,stamp=q*2+arm;
        if(row<0)continue;
        for(auto j=hp[row];j<hp[row+1];++j){
            int term=hi[j];if(term<0)continue;
            for(auto k=ptr[term];k<ptr[term+1];++k){
                int d=docs[k];
                if(seen[d]!=stamp){seen[d]=stamp;first[d]=term;}
                else if(first[d]!=term)first[d]=-2;
            }
        }
        for(auto j=ip[q];j<ip[q+1];++j){
            int term=it[j];if(term<0)continue;
            auto &v=out[j];
            for(auto k=ptr[term];k<ptr[term+1];++k){
                int d=docs[k];if(seen[d]!=stamp||first[d]==term)continue;
                bool diff=docuid[d]!=user[q]&&docuid[d]!=user[row];
                bool prior=dt[d]<qt[q];
                if(!arm){v[2]|=prior;v[3]|=diff;}
                if(prior&&diff){v[arm]=1;break;}
            }
        }
    }
    std::ofstream file(g/"flags.bin",std::ios::binary);
    if(!file.write(reinterpret_cast<char*>(out.data()),out.size()*sizeof(out[0])))throw std::runtime_error("write");
}
