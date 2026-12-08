#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int64_t links(int nquery,int ndoc,const int64_t* qo,const int* item,
        const int64_t* ho,const int* hist,const int64_t* ptr,const int* docs,
        const int* excluded,const char* dest){
    FILE* f=fopen(dest,"wb");if(!f)return -1;
    std::vector<int> head(ndoc,-1),seen,next,positions;
    std::vector<std::array<int,3>> batch;long long total=0;
    for(int q=0;q<nquery;q++){
        batch.clear();seen.clear();next.clear();positions.clear();
        for(int j=ho[q];j<ho[q+1];j++){
            int a=hist[j];if(a<0)continue;
            for(auto k=ptr[a];k<ptr[a+1];k++){
                int d=docs[k];if(d==excluded[q])continue;
                if(head[d]<0)seen.push_back(d);
                next.push_back(head[d]);positions.push_back(j);head[d]=int(next.size())-1;
            }
        }
        for(int r=qo[q];r<qo[q+1];r++){
            int t=item[r];if(t<0)continue;
            for(auto k=ptr[t];k<ptr[t+1];k++){
                int d=docs[k];for(int j=head[d];j>=0;j=next[j]){
                    int h=positions[j];if(hist[h]!=t)batch.push_back({r,d,h});
                }
            }
        }
        if(fwrite(batch.data(),sizeof(batch[0]),batch.size(),f)!=batch.size()){fclose(f);return -2;}
        total+=batch.size();for(int d:seen)head[d]=-1;
    }fclose(f);return total;
}
