#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t buyers = 1u << 22;
constexpr uint32_t buyer_mask = buyers - 1;
struct Table {
    const uint32_t* offset;
    const uint32_t* posts;
    int last_id;
    std::pair<const uint32_t*, const uint32_t*> prior(int id, uint32_t limit) const {
        if (id <= 0 || id > last_id) return {posts, posts};
        const auto a = posts + offset[id];
        const auto z = posts + offset[id+1];
        return {a,std::lower_bound(a,z,limit)};
    }
};

bool owns(const uint32_t* a, const uint32_t* z, uint32_t uid) {
    if (!uid) return false;
    for (; a!=z; ++a) if ((*a & buyer_mask)==uid) return true;
    return false;
}
}

extern "C" void lookup(int feeds, int64_t origin, int width, const int32_t* clock,
        const int32_t* uid, const int32_t* offsets, const int32_t* items,
        const int32_t* anchors, int anchor_width,
        const uint32_t* hp, const uint32_t* hd, int mh, const uint32_t* sp,
        const uint32_t* sd, int ms, float* out) {
    const Table h{hp,hd,mh}, s{sp,sd,ms};
    std::vector<uint64_t> marks(3ull * buyers);
    std::vector<int> order;
    std::vector<std::array<uint32_t,2>> degrees;
    for (int f=0; f<feeds; ++f) {
        const uint32_t customer=uid[f];
        const int64_t elapsed=clock[f]-origin;
        const uint32_t b=std::clamp<int64_t>(elapsed<0?0:elapsed/width,0,64);
        const uint32_t limit=b*buyers;
        const uint64_t token=uint64_t(f+1)<<32;
        const int32_t* history=anchors+size_t(f)*anchor_width;
        for (int k=0;k<anchor_width;++k) {
            const int id=history[k];
            if (id<=0 || std::find(history,history+k,id)!=history+k) continue;
            const auto [a,z]=h.prior(id,limit);
            int degree=int(z-a);
            if (degree==1 || degree==5 || degree==33) degree-=owns(a,z,customer);
            if (degree<=0) continue;
            const int group=degree<=4?0:degree<=32?1:2;
            for (auto it=a;it!=z;++it) {
                const uint32_t donor=*it & buyer_mask;
                if (donor==customer) continue;
                uint64_t& state=marks[size_t(group)*buyers+donor];
                // A zero suffix means multiple distinct anchors contributed.
                if ((state>>32)!=uint64_t(f+1)) state=token+uint32_t(id);
                else if (uint32_t(state)!=uint32_t(id)) state=token;
            }
        }
        const int first=offsets[f], last=offsets[f+1], size=last-first;
        degrees.resize(size);
        for (int j=first;j<last;++j) {
            const int id=items[j];
            const auto [ha,hz]=h.prior(id,limit);
            const auto [sa,sz]=s.prior(id,limit);
            std::array<int,3> common{};
            int history_buyers=0;
            for (auto it=ha;it!=hz;++it) {
                const uint32_t donor=*it & buyer_mask;
                if (donor==customer) continue;
                ++history_buyers;
                for (int g=0;g<3;g++) {
                    const uint64_t state=marks[size_t(g)*buyers+donor];
                    if ((state>>32)==uint64_t(f+1) && uint32_t(state)!=uint32_t(id)) ++common[g];
                }
            }
            const int exposure_buyers=int(sz-sa)-int(owns(sa,sz,customer));
            degrees[j-first]={uint32_t(history_buyers),uint32_t(exposure_buyers)};
            float* x=out+size_t(j)*10;
            x[0]=std::log1p(float(history_buyers));x[1]=std::log1p(float(exposure_buyers));
            x[2]=x[0]-x[1];
            for (int g=0;g<3;g++) x[6+g]=std::log1p(float(common[g]));
            x[9]=common[0]+common[1]+common[2]>0;
        }
        order.resize(size);
        for (int k=0;k<3;++k) {
            for (int j=0;j<size;++j) order[j]=first+j;
            auto less = [&](int i, int j) {
                const auto left=degrees[i-first], right=degrees[j-first];
                if (k<2) return left[k]<right[k];
                return uint64_t(1+left[0])*(1+right[1]) < uint64_t(1+right[0])*(1+left[1]);
            };
            std::sort(order.begin(),order.end(),less);
            for (int i=0;i<size;) {
                int j=i+1;
                while (j<size && !less(order[i], order[j])) ++j;
                const float rank=float(i+j)/(2*size);
                for (int q=i;q<j;q++) out[size_t(order[q])*10+3+k]=rank;
                i=j;
            }
        }
    }
}
