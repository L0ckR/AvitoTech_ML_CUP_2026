"""Learn which historical event codes correspond to labeled source-feed interactions."""
import json

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_item_embeddings
from ..dec04_ensemble.mixer import HOST
from ..dec04_signal.competition import load
from ..fdx_pilot.blend import FLAT

OUT=HOST/'dec05_event_weights'
ARMS=('all','observed','feed_open','shuffled')


def estimate():
    with np.load(HOST/'dec05_delayed/labels.npz') as data:
        old,new,cut,buyers,ts=[data[k] for k in ('ids','later','prefix','user','ts')]
    tab=pl.read_parquet(FLAT/'train/feeds.parquet')
    co,n,ho,h=[tab[k].to_numpy() for k in ('cand_off','M','hist_off','H')]
    ci,y,hi,event,source=[load('train',k) for k in (
        'cand_item_id','cand_target','hist_item_id','hist_event_type','hist_event_source')]
    split_time=np.quantile(ts,.65)
    held=ts>=split_time
    train=(~held)&(~np.isin(buyers,buyers[held]))
    count=np.zeros((2,512,2),'i8')
    for k in np.flatnonzero(train|held):
        i,j=old[k],new[k]
        previous=set(hi[ho[i]:ho[i]+h[i]])
        row=slice(co[i],co[i]+n[i])
        labels=dict(zip(ci[row],y[row]))
        for r in range(ho[j]+cut[k]-1,ho[j]-1,-1):
            item=hi[r]
            if item>0 and item in labels and item not in previous:
                # Count the first newly observed action per distinct offered item.
                count[int(held[k]),int(event[r])*32+int(source[r]),int(labels[item])]+=1
                previous.add(item)
    total=count[0].sum(0)
    base=total[1]/total.sum()
    rates=(count[0,:,1]+20*base)/(count[0].sum(1)+20.)
    def nll(rate):
        return float(-(count[1,:,1]@np.log(rate)+count[1,:,0]@np.log1p(-rate))/count[1].sum())
    report=dict(earlier_feeds=int(train.sum()),later_feeds=int(held.sum()),
                nll_constant=nll(np.full_like(rates,base)),nll_learned=nll(rates),
                train_candidates=int(count[0].sum()),held_candidates=int(count[1].sum()),
                codes=[dict(event=int(k//32),source=int(k%32),fit=count[0,k].tolist(),
                            held=count[1,k].tolist(),probability=float(rates[k])) for k in np.flatnonzero(count.sum((0,2)))])
    (OUT/'mapping.json').write_text(json.dumps(report,indent=2)+'\n')
    print('held source loss',report['nll_constant'],report['nll_learned'],flush=True)
    # A rare or unseen action retains the average prior; cap odds before the history aggregation.
    return np.clip((rates/(1-rates))/(base/(1-base)),.05,20).astype('f4')


def extract(split,weights):
    tab=pl.read_parquet(FLAT/split/'feeds.parquet')
    co,n,ho,h=[tab[k].to_numpy() for k in ('cand_off','M','hist_off','H')]
    ce,he,et,hs=[load(split,k) for k in ('cand_emb_idx','hist_emb_idx','hist_event_type','hist_event_source')]
    emb=read_item_embeddings(split)
    rng=np.random.default_rng(863992)
    out=np.zeros((int(n.sum()),len(ARMS)),'f4')
    for i in range(len(n)):
        count=min(h[i],64)
        loc=np.arange(count)
        sl=slice(ho[i],ho[i]+count)
        valid=he[sl]>=0
        if not valid.any():continue
        hr=he[sl][valid]
        code=32*et[sl][valid].astype('i4')+hs[sl][valid].astype('i4')
        w=weights[code]
        shuffled=w.copy()
        age=loc[valid]
        for part in np.array_split(np.arange(len(hr)),min(4,len(hr))):
            shuffled[part]=rng.permutation(shuffled[part])
        wmat=np.column_stack((np.ones(len(hr),'f4'),w,np.where(code==33,1.,.05),shuffled))
        wmat*=(.5**(age/24.))[:,None]
        wmat=(wmat/wmat.sum(axis=0)).astype('f4')
        r=slice(co[i],co[i]+n[i])
        cr=ce[r]
        a,b=emb[np.maximum(0,cr)].astype('f4'),emb[hr].astype('f4')
        a[cr<0]=0
        a/=np.maximum(1.,np.linalg.norm(a,axis=1))[:,None]
        b/=np.maximum(1.,np.linalg.norm(b,axis=1))[:,None]
        # Smooth maximum over the prior, time-ordered user interactions.
        out[r]=np.log(np.exp(8.*(a@b.T))@wmat)/8.
    if not np.isfinite(out).all():raise ValueError('Nonfinite affinity score')
    np.save(OUT/f'{split}.npy',out)
    print(split,out.shape,flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    lookup=estimate()
    for split in ('val','test'):extract(split,lookup)
