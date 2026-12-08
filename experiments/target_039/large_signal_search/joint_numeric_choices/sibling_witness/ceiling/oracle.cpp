#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Crossing { double gap,change; };
extern "C" void measure(int nf,const int *off,const int *item,const float *sf,const signed char *y,const unsigned char *eligible,double *out){
    #pragma omp parallel for schedule(dynamic,32)
    for(int f=0;f<nf;f++){
        int a=off[f],n=off[f+1]-a;
        std::vector<int> order(n),left,right;std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int i,int j){
            if(sf[a+i]!=sf[a+j])return sf[a+i]>sf[a+j];
            if(y[a+i]!=y[a+j])return y[a+i]<y[a+j];
            return item[a+i]<item[a+j];
        });
        std::vector<double> d(n);double dcg=0.,norm=0.;int m=0;
        for(int i=0;i<n;i++){
            int j=order[i];d[i]=1/std::log2(i+2.);m+=y[a+j];dcg+=d[i]*y[a+j];
            (eligible[a+j]?left:right).push_back(j);
        }
        for(int i=0;i<m;i++)norm+=d[i];
        double *res=out+4*f;
        if(!m){res[0]=1.;res[1]=1.;res[2]=1.;res[3]=1.;continue;}
        double base=dcg/norm;res[0]=base;double up=base,down=base;
        if(!left.empty()&&!right.empty()){
            int nr=right.size();double v=0.;
            for(int j=0;j<nr;j++)v+=d[j]*y[a+right[j]];
            for(size_t i=0;i<left.size();i++)v+=d[nr+i]*y[a+left[i]];
            v/=norm;
            std::vector<Crossing> ev;
            for(size_t i=0;i<left.size();i++)for(int j=0;j<nr;j++){
                double dy=y[a+left[i]]-y[a+right[j]];
                if(dy!=0.)ev.push_back({double(sf[a+right[j]])-double(sf[a+left[i]]),dy*(d[i+j]-d[i+j+1])/norm});
            }
            if(!ev.empty()){
                std::sort(ev.begin(),ev.end(),[](auto &x,auto &z){return x.gap<z.gap;});down=std::max(down,v);
                if(ev[0].gap>0.)up=std::max(up,v);
                for(size_t i=0;i<ev.size();){
                    double gap=ev[i].gap;
                    do {v+=ev[i++].change;} while(i<ev.size()&&ev[i].gap==gap);
                    if(gap<0.)down=std::max(down,v);
                    if(i==ev.size()||ev[i].gap>0.)up=std::max(up,v);
                }
            }
        }
        res[1]=std::max(up,down);res[2]=up;res[3]=down;
    }
}
