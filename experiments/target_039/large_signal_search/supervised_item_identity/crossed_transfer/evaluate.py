"""Evaluate the frozen metric correction on every candidate in each official validation slate."""
import json

import numpy as np
from ..crossed_menus import WORK
from .fit import HERE, normalized
from ...sequential_transducer.data import Shard,vectors
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,merge,official_scorer
from ..evaluate import GRID,fit_weight


def compute(split,models):
    bank=vectors(split); out={k:[] for k in ('f','i','y','cosine',*models)}
    for part in range(64):
        d=Shard(split,part);feed=np.repeat(d.feed,d.size);owner=np.repeat(np.arange(len(d)),d.size);u=normalized(d.user)
        out['f'].append(feed);out['i'].append(d.iid);out['y'].append(d.target)
        target={k:np.empty(len(feed),'f8') for k in ('cosine',*models)}
        projected={key:u@weights for key,weights in models.items()}
        for start in range(0,len(feed),16384):
            sl=slice(start,start+16384);idx=d.idx[sl];v=normalized(bank[idx.clip(0)]);v[idx<0]=0
            own=owner[sl];target['cosine'][sl]=np.einsum('ij,ij->i',u[own],v)
            for arm,z in projected.items():target[arm][sl]=np.einsum('ij,ij->i',z[own],v)
        for arm,z in target.items():out[arm].append(z)
    x={k:np.concatenate(v) for k,v in out.items()}; order=np.lexsort((x['i'],x['f']))
    return {k:v[order] for k,v in x.items()}


def main():
    d,meta=inputs();wfile=WORK/'crossed-bilinear.npz'
    with np.load(wfile) as w:alpha=w['alpha'].item(); models={k:w[k] for k in ('real','sham')}
    raw=compute('val',models)
    for k in ('f','i','y'):assert np.array_equal(d[k],raw[k])
    st,n=components(d['f']);cal=d['prior'];base=d['b'];assert cal[st].sum()==2524
    scores=dict(base=base,cosine=raw['cosine']);coeff={};scaled={}
    for arm in models:
        delta=raw[arm];delta=delta-np.repeat(np.add.reduceat(delta,st)/n,n)
        scale=float(delta[cal].std());xd=delta/scale;scaled[arm]=xd
        scores[arm],weight=fit_weight(base,xd,d);weight['within_slate_sd']=scale;coeff[arm]=weight
        scores[arm+'_fixed']=merge(base,xd,1/8)
        scores[arm+'_alone']=alpha*raw['cosine']+raw[arm]
    scores['sham_real_weight']=merge(base,scaled['sham'],coeff['real']['weight']);judge=official_scorer();waves={}
    for tag,mask in [('early',(d['t']>FIT_END)&(d['t']<=TUNE_END)),('late',d['t']>TUNE_END)]:
        f,i,y=(d[k][mask] for k in ('f','i','y'));stats={arm:assess(s[mask],f,i,y,judge) for arm,s in scores.items()};_,size=components(f)
        assert len(size)==(2069 if tag=='early' else 4811)
        contrasts=[('real','base'),('sham','base'),('real','sham'),('real','sham_real_weight'),('real_fixed','base'),('sham_fixed','base'),('real_alone','cosine'),('real_alone','sham_alone')]
        waves[tag]=dict(feeds=len(size),candidates=len(f),scores={a:float(s['ndcg'].mean()) for a,s in stats.items()},
                         comparisons={a+'_vs_'+b:compare(stats[a],stats[b],y) for a,b in contrasts})
    result=dict(seed=401653,metric_sha256=digest(wfile),protected_base_sha256=meta['prior_sha256'],judge_sha256=meta['judge_sha256'],calibration=coeff,grid=GRID,waves=waves)
    (HERE/'official.json').write_text(json.dumps(result,indent=2)+'\n');print({k:{a:round(c['delta'],7) for a,c in v['comparisons'].items()} for k,v in waves.items()},flush=True)

if __name__=='__main__':main()
