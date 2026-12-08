#include <algorithm>
#include <cstdint>

extern "C" void find_returns(int first,int n,const int *off,const int *id,const uint8_t *ok,const int *start,
                             const int *until,const int *ordered,const int64_t *hp,const int *hid,uint8_t *out) {
    #pragma omp parallel for schedule(dynamic,32)
    for(int i=0;i<n;i++) {
        const int g=first+i;
        if(!ok[g])continue;
        for(int row=off[i];row<off[i+1];row++) {
            const int it=id[row];if(it<=0)continue;
            bool now=std::binary_search(hid+hp[g],hid+hp[g+1],it);
            bool before=false;
            for(int o=start[g];o<until[g];o++) {
                int h=ordered[o];if(std::binary_search(hid+hp[h],hid+hp[h+1],it)){before=true;break;}
            }
            out[row]=int(now)+2*int(before);
        }
    }
}
