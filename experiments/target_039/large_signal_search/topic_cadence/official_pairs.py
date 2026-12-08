"""Official realized group choices within the same category and matched predicted odds."""
import json
import numpy as np
from scipy.special import softmax
from .data import HERE,WORK,MENU
from .model import acc
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,components
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply

def main():
    rr,_,_,raw,_=baselines();keys,old,recent=arrays('val')
    assert keys.equals(rr.select('feed_id','item_id').cast(keys.schema))
    f,y,t=(rr[k].to_numpy() for k in ['feed_id','target','timestamp']);st,n=components(f)
    receipt=json.loads((HERE.parent/'exact_covisits/recent/submission.json').read_text())
    base=apply(raw['choice_release'],old,recent,f,receipt['calibration'])
    z=np.load(MENU/'val.npz')['topic'];p=dict(np.load(WORK/'predictions.npz'))
    weights=json.loads((HERE/'results.json').read_text())['weights'];sigs={'personal_recency':p['recency']}
    for k,arm in [('true_cadence','sequence_only'),('true_full','real'),('permuted_full','sham')]:
        tags=(['recency','mean_position'] if k!='true_cadence' else [])+(['clumps_sham','alternation_sham'] if arm=='sham' else ['clumps_real','alternation_real'])
        w=weights[arm];sigs[k]=sum(p[j]*co/sc for j,co,sc in zip(tags,w['coef'][1:],w['scale']))
    report={}
    for wave,keep in [('early',(t[st]>FIT_END)&(t[st]<=TUNE_END)),('late',t[st]>TUNE_END)]:
        records=[]
        for a,sz in zip(st[keep],n[keep]):
            sl=slice(a,a+sz);ns,ix=np.unique(z[sl],return_inverse=True)
            cnt=np.bincount(ix);pos=np.bincount(ix,weights=y[sl]);odds=np.bincount(ix,weights=softmax(base[sl].astype(float)))
            u,v=np.triu_indices(len(ns),1)
            mask=(ns[u]>=0)&(ns[v]>=0)&(ns[u]//64==ns[v]//64)&(abs(np.log(cnt[u]/cnt[v]))<=.35)&(abs(np.log(odds[u]/odds[v]))<=.2)&((pos[u]>0)^(pos[v]>0))
            u=u[mask];v=v[mask]
            if not len(u):continue
            winner=np.where(pos[u]>0,1,-1)
            scores={k:np.bincount(ix,weights=s[sl])/cnt for k,s in sigs.items()}
            scores['frozen_odds']=odds
            records.append((len(u),{k:acc((sc[u]-sc[v])*winner) for k,sc in scores.items()}))
        report[wave]=dict(feeds=len(records),pairs=sum(k for k,_ in records),accuracy={k:float(np.mean([b[k] for _,b in records])) for k in records[0][1]})
    (HERE/'official-pairs.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
