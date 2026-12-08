// Count whether a distinct earlier buyer has interacted with the candidate and a distinct historical listing.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
template<typename T>
std::vector<T> load(const fs::path& file) {
    std::ifstream stream(file, std::ios::binary);
    std::array<char,8> prefix{};
    stream.read(prefix.data(), prefix.size());
    if (!stream || std::memcmp(prefix.data(), "\x93NUMPY",6)!=0) throw std::runtime_error("Unrecognized npy " + file.string());
    uint32_t size=0;
    if (prefix[6]==1) {
        uint16_t n=0;
        stream.read(reinterpret_cast<char*>(&n),sizeof(n));size=n;
    } else if (prefix[6]==2 || prefix[6]==3) {
        stream.read(reinterpret_cast<char*>(&size),sizeof(size));
    } else throw std::runtime_error("NumPy version");
    std::string header(size,' ');
    stream.read(header.data(),size);
    std::string type = sizeof(T)==4 ? "'<i4'" : "'<i8'";
    if (header.find(type)==std::string::npos || header.find("False")==std::string::npos) throw std::runtime_error("Array dtype or ordering: " + file.string());
    auto bytes=fs::file_size(file)-uint64_t(stream.tellg());
    if (bytes%sizeof(T)) throw std::runtime_error("Invalid row size");
    std::vector<T> data(bytes/sizeof(T));
    if (bytes && !stream.read(reinterpret_cast<char*>(data.data()),bytes)) throw std::runtime_error("Truncated array");
    return data;
}

int main(int argc,char**argv) {
    if (argc!=3) throw std::runtime_error("Expected index directory and donor count");
    fs::path base=argv[1];
    const int docs=std::stoi(argv[2]);
    auto ptr=load<int64_t>(base/"indptr.npy");
    auto edges=load<int32_t>(base/"docs.npy");
    auto items=load<int32_t>(base/"query_item.npy");
    auto hist=load<int32_t>(base/"history.npy");
    auto ip=load<int64_t>(base/"query_off.npy");
    auto hp=load<int64_t>(base/"hist_off.npy");
    auto exclude=load<int32_t>(base/"excluded_doc.npy");
    if (ip.size()!=hp.size() || ip.size()!=exclude.size()+1 || ip.back()!=int64_t(items.size()) || hp.back()!=int64_t(hist.size()) || ptr.back()!=int64_t(edges.size())) throw std::runtime_error("Misaligned offsets");
    std::vector<int32_t> owner(docs,-1),first(docs,-1);
    std::vector<std::array<uint8_t,2>> result(items.size(),{0,0});
    for(size_t q=0;q<exclude.size();++q) {
        for(auto j=hp[q];j<hp[q+1];++j) {
            int term=hist[j];
            if (term<0) continue;
            for(auto k=ptr[term];k<ptr[term+1];++k) {
                int doc=edges[k];
                if (owner[doc]!=int(q)) {
                    owner[doc]=int(q);first[doc]=term;
                } else if (first[doc]!=term) first[doc]=-2;
            }
        }
        for(auto j=ip[q];j<ip[q+1];++j) {
            int term=items[j];
            if (term<0) continue;
            for(auto k=ptr[term];k<ptr[term+1];++k) {
                int doc=edges[k];
                if (owner[doc]!=int(q) || first[doc]==term) continue;
                result[j][1]=1;
                if (doc!=exclude[q]) {
                    result[j][0]=1;break;
                }
            }
        }
    }
    std::ofstream out(base/"flags.bin",std::ios::binary);
    out.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(result[0]));
    if(!out) throw std::runtime_error("Incomplete output");
}
