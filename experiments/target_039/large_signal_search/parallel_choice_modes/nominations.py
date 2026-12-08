import json

import numpy as np
import polars as pl
from scipy.optimize import minimize

from .run import prepare,HERE,KEY
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply,arrays,HERE as COV
from ..choice_expert.evaluate import components,FIT_END,TUNE_END
from ..all_shards_boost.evaluate import measure
from ..revisit_duels.evaluate import movement

SUP=('choice','neural','tree')
AUX=('transition','action','neighbor')


def no_label_ranks(values,f,i,st,n):
    order=np.lexsort((i,-values,f));position=np.arange(len(f))-np.repeat(st,n)+1
    rank=np.empty(len(f),dtype='i4');rank[order]=position
    # Last rank of a tied group; a top-k designation never depends on item IDs inside a tie.
    last=np.r_[np.flatnonzero((f[order][1:]!=f[order][:-1]) | (values[order][1:]!=values[order][:-1])),len(f)-1]
    upper=np.empty_like(rank);upper[order]=np.repeat(position[last],np.diff(np.r_[-1,last]))
    return rank,upper


def design(source,f,i,st,n):
    rb=no_label_ranks(source['incumbent'],f,i,st,n)[0]
    k=list(SUP+AUX)
    rr=np.stack([no_label_ranks(source[nm],f,i,st,n)[1] for nm in k],axis=1)
    top10=rr<=10;top3=rr<=3
    sc=top10[:,:len(SUP)].sum(1)
    aux=top10[:,len(SUP):].sum(1)
    fields=[*top3.T,*top10.T,sc>=2,aux>=2,(sc>=1)&(aux>=1)]
    x=np.stack(fields,1).astype('f4')
    x[rb<=30]=0
    return x,rb,dict(supervised=sc>0,behavioral=aux>0,both=(sc>0)&(aux>0),two_behavioral=aux>=2)


def fit_score(base,x,f,y,cal):
    xx=x[cal].astype(float);b=base[cal].astype(float);s,n=components(f[cal])
    target=y[cal].astype(float);target/=np.repeat(np.add.reduceat(target,s),n)
    def fun(w):
        v=b+xx@w;z=v-np.repeat(np.maximum.reduceat(v,s),n)
        p=np.exp(z);p/=np.repeat(np.add.reduceat(p,s),n)
        return -(target@np.log(p.clip(1e-100)))/len(n)+.0003*(w@w),xx.T@(p-target)/len(n)+.0006*w
    opt=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-3.,3.)]*x.shape[1],options={'ftol':1e-15,'gtol':1e-8})
    assert opt.success,opt.message
    return (base.astype(float)+x@opt.x).astype('f4'),opt.x.tolist()


def matched(marks,rb,f,i,cat,y,mask):
    f,i,cat,y,rb=[a[mask] for a in (f,i,cat,y,rb)];st,n=components(f)
    result={}
    for tag,status in marks.items():
        flag=status[mask]
        aa=[];bb=[]
        for a,size in zip(st,n):
            sl=slice(a,a+size);hit=flag[sl];r=rb[sl];category=cat[sl]
            # One-to-one nearest-rank matching on measured covariates; no target information.
            for key in np.unique(category[(r>30)&hit]):
                left=np.flatnonzero(hit&(category==key)&(r>30))
                right=np.flatnonzero(~hit&(category==key)&(r>30)).tolist()
                for l in left[np.argsort(r[left],kind='stable')]:
                    if not right:break
                    q=min(range(len(right)),key=lambda j:abs(int(r[right[j]])-int(r[l])))
                    if abs(int(r[right[q]])-int(r[l]))>max(3,int(size*.05)):continue
                    aa.append(a+l);bb.append(a+right.pop(q))
        aa=np.asarray(aa,dtype='i4');bb=np.asarray(bb,dtype='i4')
        a,b=y[aa],y[bb]
        result[tag]=dict(pairs=len(aa),feeds=np.unique(f[aa]).size,positive_nominee=int(a.sum()),
                         positive_control=int(b.sum()),wins=int(((a>0)&(b==0)).sum()),
                         losses=int(((a==0)&(b>0)).sum()),
                         mean_rank_offset=float((rb[aa]-rb[bb]).mean()) if len(aa) else None)
    return result


def main():
    raw,allow,_,archive,_=baselines()
    f,i,t,y,u=[raw[k].to_numpy() for k in (*KEY,'timestamp','target','user_id')]
    keys,old,new=arrays('val')
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    from ..exact_covisits.release.features import VAL
    cats=pl.read_parquet(str(VAL/'*.parquet'),columns=KEY+['category_id']).explode(['item_id','category_id']).sort(KEY)
    assert cats.select(KEY).cast(raw.select(KEY).schema).equals(raw.select(KEY))
    cat=cats['category_id'].to_numpy()
    sources=prepare(raw,base);st,n=components(f);out={};scores={};weights={}
    midpoint=np.median(t[st][allow[st]])
    first=allow&(t<=midpoint);second=allow&(t>midpoint)
    first&=~np.isin(u,np.unique(u[second&(u>0)]))
    masks={'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    for arm,values in sources.items():
        x,rb,marks=design(values,f,i,st,n)
        for name,cal in [('all',allow),('first',first)]:
            scores[arm+'_'+name],weights[arm+'_'+name]=fit_score(base,x,f,y,cal)
        out[arm]={w:matched(marks,rb,f,i,cat,y,m) for w,m in masks.items()}
        out[arm]['old_hold']=movement(scores[arm+'_first'],base,f,i,y,second)
    waves=measure(raw,base,scores)
    for w,mask in masks.items():
        waves[w]['to_parent']=movement(scores['real_all'],base,f,i,y,mask)
        waves[w]['to_control']=movement(scores['real_all'],scores['control_all'],f,i,y,mask)
    receipt=dict(weights=weights,matched=out,waves=waves)
    (HERE/'nominations.json').write_text(json.dumps(receipt,indent=2,default=lambda n:int(n))+'\n')
    print({w:a['to_parent'] for w,a in waves.items()},flush=True)

if __name__=='__main__':main()
