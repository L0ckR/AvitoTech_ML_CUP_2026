#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>
struct Event {
    int32_t buyer_index,old_id,new_id,anchors;
    int16_t old_pos,new_pos;
    int8_t old_y,new_y,old_reach,new_reach;
    float cosine;
    int32_t same_fine;
};
static_assert(sizeof(Event)==32);
struct Choice {int ix;float weight;float cosine;};
extern "C" int build(int users,const int32_t *panels,const int64_t *off,
           const int32_t *id,const int32_t *vec,const int8_t *cat,const int16_t *pos,const int8_t *target,
           const int8_t *emb,const int16_t *code,const char *path,int64_t *cnt) {
    FILE *out=fopen(path,"wb");if(!out)return 0;
    std::unordered_map<int,int> old,newer;
    std::vector<int> removed,entered;
    std::vector<Choice> old_best,new_best;
    for(int g=0;g<users;g++){
        int ia=panels[2*g],ib=panels[2*g+1],la=-1,lb=-1;
        old.clear();newer.clear();removed.clear();entered.clear();
        for(int k=off[ia];k<off[ia+1];k++){
            if(target[k]>0)la=std::max(la,int(pos[k]));
            if(id[k]<=0)continue;
            auto st=old.emplace(id[k],k);
            if(!st.second)st.first->second=-1;
        }
        for(int k=off[ib];k<off[ib+1];k++){
            if(target[k]>0)lb=std::max(lb,int(pos[k]));
            if(id[k]<=0)continue;
            auto st=newer.emplace(id[k],k);
            if(!st.second)st.first->second=-1;
        }
        int shared=0;
        for(auto [item,row]:old){
            auto it=newer.find(item);
            if(it!=newer.end()){
                if(row>=0&&it->second>=0)shared++;
            }else if(row>=0 &&vec[row]>=0)removed.push_back(row);
        }
        if(shared<2)continue;
        cnt[0]++;
        for(auto [item,row]:newer) if(row>=0&&vec[row]>=0&&!old.count(item))entered.push_back(row);
        cnt[1]+=entered.size();cnt[2]+=removed.size();
        old_best.assign(removed.size(),{-1,0,0});new_best.assign(entered.size(),{-1,0,0});
        for(size_t b=0;b<entered.size();b++){
            int j=entered[b];
            for(size_t a=0;a<removed.size();a++){
                int i=removed[a];
                if(cat[i]!=cat[j]||code[vec[i]]<0||code[vec[j]]<0||code[vec[i]]/64!=code[vec[j]]/64)continue;
                double ratio=(3.+pos[i])/(3.+pos[j]);
                if(ratio<.5||ratio>2)continue;
                const int8_t *v=emb+int64_t(vec[i])*128,*w=emb+int64_t(vec[j])*128;
                int xy=0,vv=0,ww=0;
                for(int k=0;k<128;k++){int x=v[k],y=w[k];xy+=x*y;vv+=x*x;ww+=y*y;}
                double sim=xy/std::sqrt(double(vv)*ww);
                if(!(sim>=.70))continue;
                float weight=sim+.045*(code[vec[i]]==code[vec[j]])-.05*std::abs(std::log(ratio));
                if(weight>old_best[a].weight || (weight==old_best[a].weight && id[j]<id[entered[old_best[a].ix]]))
                    old_best[a]={int(b),weight,float(sim)};
                if(weight>new_best[b].weight || (weight==new_best[b].weight && id[i]<id[removed[new_best[b].ix]]))
                    new_best[b]={int(a),weight,float(sim)};
            }
        }
        for(size_t b=0;b<entered.size();b++){
            int a=new_best[b].ix;
            if(a<0||old_best[a].ix!=int(b))continue;
            int i=removed[a],j=entered[b];
            Event v{g,id[i],id[j],shared,pos[i],pos[j],target[i],target[j],int8_t((la>pos[i])?2:la==pos[i]),
                    int8_t((lb>pos[j])?2:lb==pos[j]),new_best[b].cosine,code[vec[i]]==code[vec[j]]};
            fwrite(&v,sizeof(v),1,out);cnt[3]++;
        }
    }
    fclose(out);return 1;
}
struct Entry {int32_t buyer,item;int16_t pos;int8_t y,verified;};
static_assert(sizeof(Entry)==12);
extern "C" void entrants(int users,const int32_t *panels,const int64_t *off,const int32_t *id,const int32_t *vec,
                    const int16_t *pos,const int8_t *target,const char *path){
    FILE *out=fopen(path,"wb");
    std::unordered_map<int,int> a,b;
    for(int j=0;j<users;j++){
        a.clear();b.clear();int pa=panels[2*j],pb=panels[2*j+1],deep=-1;
        for(int k=off[pa];k<off[pa+1];k++)if(id[k]>0){auto x=a.emplace(id[k],k);if(!x.second)x.first->second=-1;}
        for(int k=off[pb];k<off[pb+1];k++){
            if(target[k]>0)deep=std::max(deep,int(pos[k]));
            if(id[k]>0){auto x=b.emplace(id[k],k);if(!x.second)x.first->second=-1;}
        }
        int common=0;
        for(auto [i,k]:a){auto it=b.find(i);if(k>=0&&it!=b.end()&&it->second>=0)common++;}
        if(common<2)continue;
        for(auto [i,k]:b){
            if(k<0||vec[k]<0||a.count(i)||pos[k]>deep)continue;
            Entry v{j,i,pos[k],target[k],int8_t(pos[k]<deep)};
            fwrite(&v,sizeof(v),1,out);
        }
    }
    fclose(out);
}
