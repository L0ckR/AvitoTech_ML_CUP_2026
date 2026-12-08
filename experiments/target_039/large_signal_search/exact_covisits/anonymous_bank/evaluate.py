"""Frozen two-bank incumbent, temporally protected calibration and footprint-restricted oracles."""
import argparse
import json

import numpy as np
import polars as pl

from .stage import HERE, WORK, VAL, KEY, ID, save
from ..recent.evaluate import arrays
from ..recent.data import HERE as RECENT
from ..bridge.evaluate import strict_oracle,bonus_ceiling
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, digest, official_scorer
from ...choice_expert.evaluate import ranked_metrics,components

MULTIPLIERS=(0,.25,.5,1,2,4)


def candidates():
    d,_=inputs();f,i,y,b,t=(d[k] for k in ('f','i','y','b','t'))
    keys,old,recent=arrays('val'); np.testing.assert_array_equal(f,keys[KEY]);np.testing.assert_array_equal(i,keys[ID])
    np.testing.assert_array_equal(i,np.fromfile(WORK/'qi.bin',dtype='i4'))
    raw=pl.scan_parquet(str(VAL/'*.parquet')).select(KEY,ID,'category_id','user_id').explode(ID,'category_id').sort(KEY,ID).collect()
    np.testing.assert_array_equal(raw[ID],i);np.testing.assert_array_equal(raw[KEY],f)
    cat=raw['category_id'].to_numpy();uid=raw['user_id'].to_numpy()
    st,n=components(f);assert np.array_equal(st,np.fromfile(WORK/'qo.bin',dtype='i8')[:-1])
    fl=np.fromfile(WORK/'flags.bin',dtype='u1').reshape(-1,2,3).astype(bool)
    assert (fl[:,:,2]<=fl[:,:,1]).all() and (fl[:,:,1]<=fl[:,:,0]).all()
    covered=old|recent;available=~covered
    masks={a:fl[:,s,k]&available for s,k,a in [(0,0,'unfiltered'),(0,1,'real'),(0,2,'strict'),(1,1,'shadow'),(1,2,'shadow_strict')]}
    cat_hits=0;total=0
    geofake=np.zeros(len(f),'?')
    for lo,size in zip(st,n):
        sl=slice(lo,lo+size);ro=np.argsort(-b[sl],kind='stable')
        real=masks['real'][sl][ro]; eligible=available[sl][ro]&~real;cats=cat[sl][ro]
        for rank in np.flatnonzero(real):
            avail=np.flatnonzero(eligible)
            if not len(avail):continue
            costs=abs(avail-rank)+(cats[avail]!=cats[rank])*(size+1)
            sel=avail[np.argmin(costs)];geofake[lo+ro[sel]]=True;eligible[sel]=False
            cat_hits+=cats[sel]==cats[rank];total+=1
    masks['same_slate_rank_category']=geofake
    coef=json.loads((RECENT/'results.json').read_text())['weights']['two_weights']
    bonus=coef['coef'][2]/coef['scale'][1]
    return d,masks,fl,bonus,uid,dict(matched=total,same_category=int(cat_hits),requested=int(masks['real'].sum()))


def metrics(mask,amplitude,b,f,i,y):
    st,n=components(f)
    adjustment=mask.astype('f8')-np.repeat(np.add.reduceat(mask.astype('f8'),st)/n,n)
    scores=(b.astype('f8')+amplitude*adjustment).astype('f4')
    return scores,ranked_metrics(scores,f,i,y)[0]


def run(freeze):
    d,masks,fl,bonus,uid,match=candidates();f,i,y,t,b=(d[k] for k in ('f','i','y','t','b'))
    st,n=components(f)
    if freeze:
        a=d['prior'];w={};assert int(a[st].sum())==2524
        for name,mask in masks.items():
            vals=[metrics(mask[a],mult*bonus,b[a],f[a],i[a],y[a])[1].mean() for mult in MULTIPLIERS]
            w[name]=dict(multiplier=MULTIPLIERS[int(np.argmax(vals))],grid=list(MULTIPLIERS),scores=vals)
        save(HERE/'frozen.json',dict(outcomes_seen='protected calibration 2524 only',bonus=bonus,arms=w,
             estimates_sha256=digest(WORK/'flags.bin'),matched_control=match,protocol_sha256=digest(HERE/'protocol.md')))
        return
    w=json.loads((HERE/'frozen.json').read_text());assert w['estimates_sha256']==digest(WORK/'flags.bin')
    rep={};judge=official_scorer()
    for wave,a in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        bb,ff,ii,yy,u=b[a],f[a],i[a],y[a],uid[a]
        starts,sizes=components(ff);base,_=ranked_metrics(bb,ff,ii,yy)
        np.testing.assert_allclose(base.mean(),{'early':.3836177174603258,'late':.3829634213681394}[wave],rtol=0,atol=1e-12)
        row={}; deltas={}
        rank=np.empty(len(ff),'i4');order=np.lexsort((ii,yy,-bb,ff));rank[order]=1+np.arange(len(ff))-np.repeat(starts,sizes)
        for name,full in masks.items():
            m=full[a];result=dict(candidates=int(m.sum()),positives=int(yy[m].sum()),feeds=int(np.maximum.reduceat(m,starts).sum()),
                positive_feeds=int(np.maximum.reduceat(m&(yy>0),starts).sum()),positive_incumbent_rank_above30=int(np.sum(m&(yy>0)&(rank>30))))
            for title,mult in [('inherited',1),('protected',w['arms'][name]['multiplier'])]:
                s,nd=metrics(m,mult*bonus,bb,ff,ii,yy)
                official=judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=s)))['ndcg']
                np.testing.assert_allclose(official,nd.mean(),atol=1e-12,rtol=0)
                rank_new=np.empty_like(rank);rank_new[np.lexsort((ii,yy,-s,ff))]=1+np.arange(len(ff))-np.repeat(starts,sizes)
                delta=nd-base;deltas[name,title]=delta
                result[title]=dict(weight_multiplier=mult,ndcg=float(official),delta=float(delta.mean()),
                    helped=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()),
                    known_user_delta=float(delta[u[starts]>0].mean()),anonymous_user_delta=float(delta[u[starts]==0].mean()),
                    positive_in_top1=int(((rank_new<=1)&(rank>1)&(yy>0)).sum()),positive_out_top1=int(((rank_new>1)&(rank<=1)&(yy>0)).sum()))
            if name in ('real','strict'):
                result['oracle']={k:float((v-base).mean()) for k,v in strict_oracle(yy,ff,ii,bb,m).items()}
                result['oracle']['single_nonnegative_bonus']=bonus_ceiling(yy,ff,ii,bb,m)
            row[name]=result
        rep[wave]=dict(feeds=len(starts),incumbent=float(base.mean()),arms=row,
            raw_supported_candidates=fl[a].sum(0).tolist(),fixed_delta_vs_controls={
                other:float((deltas['real','inherited']-deltas[other,'inherited']).mean()) for other in ['shadow','same_slate_rank_category']})
    comp=np.fromfile(WORK/'component.bin','i4');z=np.bincount(comp)
    capture=dict(representatives=int((z>0).sum()),multi_snapshot_components=int((z>1).sum()),largest_snapshot_component=int(z.max()),
                 donor_snapshots_before_shifted_prefix_collapse=len(comp),fixed_bonus=bonus,match=match,waves=rep)
    save(HERE/'results.json',capture)
    print({k:(v['arms']['real'],v['arms']['strict']['inherited']['delta']) for k,v in rep.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','evaluate'));run(p.parse_args().mode=='freeze')
