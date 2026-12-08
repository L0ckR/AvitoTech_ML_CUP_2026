"""Does a donor's return to one listing discriminate real choices at the same incumbent rank?"""
import argparse
import json

import numpy as np
import polars as pl

from .data import HERE, WORK
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END, TUNE_END, ranked_metrics, components
from ..cross_category_audience.evaluate import combine
from ..observed_item_conversion.evaluate import rescored
from ..exact_covisits.recent.release import apply, arrays, depths, HERE as RECENT, WORK as BANK
from ..exact_covisits.release.features import OUT
from ..all_shards_boost.evaluate import measure


def features(items,queries):
    seen,twice,prox,returned,intermediate=items.T.astype(float)
    pair,win,lose=queries.T.astype(float)
    # Log counts and empirical fractions are zero for a completely unseen ID or comparison.
    coverage=[np.log1p(seen), twice/(4+seen), prox/(4+seen), np.log1p(pair)]
    global_roles=[returned/(4+twice),intermediate/(4+prox)]
    personal_roles=[np.log1p(win),np.log1p(lose)]
    return coverage, global_roles, personal_roles


def movement(pred,base,f,ids,y,mask):
    ff,ii,yy=f[mask],ids[mask],y[mask]
    a,top=ranked_metrics(pred[mask],ff,ii,yy)
    b,old=ranked_metrics(base[mask],ff,ii,yy)
    r=depths(base[mask],ff,ii,yy);s=depths(pred[mask],ff,ii,yy)
    return dict(delta=float((a-b).mean()),first_fixed=int(((yy[top]==1)&(yy[old]==0)).sum()),
                first_lost=int(((yy[top]==0)&(yy[old]==1)).sum()),
                deep_to_top10=int(((r>30)&(s<=10)&(yy>0)).sum()),
                top10_to_deep=int(((s>30)&(r<=10)&(yy>0)).sum()))


def capacity(b,f,i,y,exposed,mask):
    f,i,y,b,exposed=[v[mask] for v in (f,i,y,b,exposed)]
    start,n=components(f);rank=depths(b,f,i,y)
    nd,_=ranked_metrics(b,f,i,y)
    oracle=b.copy()
    chosen=np.zeros(len(f),bool)
    # The gain from inserting a positive cannot decrease with its starting depth:
    # every intervening negative adds a discount difference and each intervening positive adds zero.
    eligible=(rank>30)&(y>0)&exposed
    choices=np.maximum.reduceat(np.where(eligible,rank,0),start)
    chosen[eligible&(rank==np.repeat(choices,n))]=True
    oracle[chosen]=np.repeat(np.maximum.reduceat(b,start)+1,n)[chosen]
    after,_=ranked_metrics(oracle,f,i,y)
    gain=np.maximum(after-nd,0)
    return dict(evidence_candidates=int(exposed.sum()), positive_candidates=int((exposed & (y>0)).sum()),
                reached_deep_positives=int(eligible.sum()), feeds_with_deep_positive=int(chosen.sum()),
                perfect_deep_to_first_or_skip=float(gain.mean()))


def main(action=False):
    prefix="action-" if action else ""
    d,fit,_,archive,_=baselines(); f,i,y,t=[d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    keys,old,recent=arrays('val')
    assert keys.cast(d.select('feed_id','item_id').schema).equals(d.select('feed_id','item_id'))
    terms=np.load(OUT['val']/'terms.npy');term=np.load(OUT['val']/'query_item.npy')
    assert (term>=0).all() and np.array_equal(terms[term],i)
    item=np.load(WORK/(prefix+'val')/'item.npy',mmap_mode='r');query=np.load(WORK/(prefix+'val')/'query.npy',mmap_mode='r')
    base_w=json.loads((RECENT/'submission.json').read_text())['calibration']
    lag=[np.fromfile(BANK/('lag-'+k)/'flags.bin',dtype='u1').reshape(-1,2)[:,0].astype(bool) for k in ('old','recent')]
    masks={'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    weights={}; report={}
    for pp,(name,bits) in enumerate([('full',[old,recent]),('lag',lag)]):
        base=apply(archive['choice_release'],*bits,f,base_w)
        data=[features(item[pp,arm,term],query[pp,arm]) for arm in range(2)]
        common=[a/2+b/2 for a,b in zip(data[0][0],data[1][0])]
        designs={'opportunity':common,'true':common+data[0][1]+data[0][2],
                 'shuffled':common+data[1][1]+data[1][2],
                 'personal':data[0][2], 'personal_shuffled':data[1][2],
                 'excess_over_shuffled':[a-b for a,b in zip(data[0][1]+data[0][2],data[1][1]+data[1][2])]}
        scores={}
        for k,feats in designs.items():
            if pp==0:
                scores[k],weights[k]=combine(base.astype(float),feats,y,fit,f)
                np.testing.assert_array_equal(scores[k],rescored(base,feats,weights[k],f))
            else:
                scores[k]=rescored(base,feats,weights[k],f)
        waves=measure(d,base,scores)
        for wave,mask in masks.items():
            waves[wave]['paired']={a+'_vs_'+b:movement(scores[a],scores[b],f,i,y,mask) for a,b in
                                   [('true','shuffled'),('true','opportunity'),('personal','personal_shuffled')]}
            flags=query[pp,0]
            waves[wave]['opportunity']={k:capacity(base,f,i,y,v,mask) for k,v in
                                        [('own_return_after_anchor',flags[:,1]>0),('either_direction',flags[:,1:].max(1)>0),
                                         ('own_return_with_any_rival',item[pp,0,term,3]>0)]}
        report[name]=waves
        print(name,{k:{a:v['delta'] for a,v in w['scores'].items()} for k,w in waves.items()},flush=True)
    (HERE/(prefix+'results.json')).write_text(json.dumps(dict(weights=weights,waves=report),indent=2)+'\n')

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--action',action='store_true');main(cli.parse_args().action)
