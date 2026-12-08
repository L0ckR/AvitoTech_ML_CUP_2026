#include "../analog_witness/common.hpp"

constexpr int history_width = 32;
constexpr int projection_width = 10;
constexpr int total_features = 60;

inline float inv_norm(const Vec &v) {
    const int squared = dot(v, v);
    return squared ? 1.0f / std::sqrt(float(squared)) : 0.f;
}

extern "C" int feature_width() { return total_features; }

// All input rows for an impression may be reordered without affecting its individual scores.
extern "C" void describe(int queries, const int64_t *offset, const Vec *emb,
    const int *item, const int8_t *cat, const float *raw, const Vec *user,
    const int *history, const int8_t *hcat, const int8_t *type, const int8_t *source,
    const Vec *projection, float *output, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 40)
    for (int q = 0; q < queries; ++q) {
        std::array<Vec,history_width> hvec;
        std::array<float,history_width> hnorm{};
        int have=0, view=0;
        const int start=q*history_width;
        for (int j=0;j<history_width;++j) {
            int i=history[start+j];
            if (i>=0) {
                hvec[j]=emb[i]; hnorm[j]=inv_norm(hvec[j]);
                if (hnorm[j]) { ++have; view+=(source[start+j]==1 && type[start+j]==1); }
            }
        }
        float unorm=inv_norm(user[q]);
        std::array<float, projection_width> uproj{};
        for (int k=0;k<projection_width;++k)
            uproj[k]=dot(user[q],projection[k])*unorm/64.f;
        for (int64_t r=offset[q];r<offset[q+1];++r) {
            float *f=output+r*total_features;
            for (int k=0;k<5;++k) f[k]=raw[r*5+k];
            f[5]=cat[r]; f[6]=have; f[7]=view; f[8]=(item[r]>=0);
            // The fixed zero vector gives unit cosine zero for an unpublished listing.
            const Vec zero{};
            const Vec &v=item[r]>=0?emb[item[r]]:zero;
            float n=inv_norm(v);
            f[9]=n?1.f/n:0.f;f[10]=dot(v,user[q])*unorm*n;
            float best=-2.f,second=-2.f,third=-2.f;
            float same=-2.f, recent=-2.f, middle=-2.f, old=-2.f;
            float view_max=-2.f, other_type=-2.f, other_source=-2.f;
            float near_sum=0.f,sum=0.f,sum2=0.f,same_sum=0.f,decayed=0.f,decay_weight=0.f;
            int same_count=0, near_count=0, winner=-1, same_age=history_width, similar=0;
            for(int j=0;j<history_width;++j) {
                if(!hnorm[j])continue;
                float s=dot(v,hvec[j])*n*hnorm[j];
                sum+=s;sum2+=s*s;similar+=(s>=.8f);
                if(s>best){third=second;second=best;best=s;winner=j;}
                else if(s>second){third=second;second=s;}else if(s>third)third=s;
                if(hcat[start+j]==cat[r]){same=std::max(same,s);same_sum+=s;++same_count;same_age=std::min(same_age,j);}
                if(j<4){recent=std::max(recent,s);near_sum+=s;++near_count;}
                else if(j<12)middle=std::max(middle,s); else old=std::max(old,s);
                if(source[start+j]==1 && type[start+j]==1)view_max=std::max(view_max,s);
                if(type[start+j]>1)other_type=std::max(other_type,s);
                if(source[start+j]>1)other_source=std::max(other_source,s);
                float w=1.f/(1.f+j);decayed+=w*s;decay_weight+=w;
            }
            const auto value=[](float s){return s< -1.01f ? -1.1f:s;};
            f[11]=value(best);f[12]=value(second);f[13]=value(third);
            f[14]=sum/std::max(1,have);f[15]=std::sqrt(std::max(0.f,sum2/std::max(1,have)-f[14]*f[14]));
            f[16]=winner;f[17]=winner<0?-1:type[start+winner];f[18]=winner<0?-1:source[start+winner];
            f[19]=winner>=0 && hcat[start+winner]==cat[r];f[20]=value(same);
            f[21]=same_sum/std::max(1,same_count);f[22]=same_count;f[23]=same_age;
            f[24]=value(recent);f[25]=near_sum/std::max(1,near_count);f[26]=value(middle);f[27]=value(old);
            f[28]=value(view_max);f[29]=value(other_type);f[30]=value(other_source);
            f[31]=similar;f[32]=decayed/std::max(decay_weight,.0001f);
            f[33]=second>-1.01f?best-second:0.f;f[34]=same>-1.01f?best-same:0.f;
            f[35]=recent>-1.01f && old>-1.01f?recent-old:0.f;
            f[36]=hcat[start];f[37]=hcat[start+1];f[38]=type[start];f[39]=source[start];
            for (int k=0;k<projection_width;++k) {
                float p=dot(v,projection[k])*n/64.f;
                f[40+k]=p; f[50+k]=p*uproj[k];
            }
        }
    }
}
