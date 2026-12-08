"""Official deterministic NDCG, exact grid reward and a decomposition by crossed ranks."""
import json

import numpy as np

from ...target_guided_updates.evaluate import assess, compare, official_scorer
from ..policy.evaluate import scores
from .common import GRID, MODES, SEEDS, SOURCE, WORK, objective, save, segment_indices, setup
from .fit import blocks


def crossing(z,new,ref):
    ranks1=new['rank'];ranks0=ref['rank'];labels=z['y']
    hist=np.zeros(5);good=0;bad=0
    for group,(a,c) in enumerate(zip(z['off'][:-1],z['off'][1:])):
        n=c-a;y=labels[a:c]>0
        if np.all(y) or not np.any(y):continue
        r0=ranks0[a:c];r1=ranks1[a:c]
        before=(r0[y,None]<r0[~y]);after=(r1[y,None]<r1[~y])
        good+=int(np.count_nonzero(after&~before));bad+=int(np.count_nonzero(before&~after))
        pop0=np.bincount(r0[y]-1,minlength=n);pop1=np.bincount(r1[y]-1,minlength=n)
        discount=1./np.log2(2.+np.arange(n));pos=np.cumsum(pop1-pop0)[:-1]
        gain=pos*(discount[:-1]-discount[1:])/z['idcg'][group]
        boundaries=np.minimum([0,1,5,10,30,n-1],n-1)
        for j in range(5):hist[j]+=gain[boundaries[j]:boundaries[j+1]].sum()
    hist/=len(z['off'])-1
    np.testing.assert_allclose(hist.sum(),np.mean(new['ndcg']-ref['ndcg']),atol=1e-14,rtol=0)
    return dict(pair_inversions_helped=good,pair_inversions_hurt=bad,
        full_ndcg_by_boundary=dict(zip(['1','2-5','6-10','11-30','31+'],hist.tolist())))


def main():
    with np.load(SOURCE/'data.npz') as arch:d={k:arch[k] for k in arch.files}
    judge=official_scorer();cached={};selected={}
    for mode in MODES:
        individual=np.stack([np.load(WORK/f'{mode}-{seed}.npy') for seed in SEEDS])
        cached[mode]=(individual,individual.astype('f8').mean(0))
    cal,_=segment_indices(d['off'],np.flatnonzero(d['cal']))
    f,i,y,b=(d[k][cal] for k in ('f','i','y','b'));ref=assess(b,f,i,y)
    for mode,(individual,mean) in cached.items():
        delta=[float(np.mean(assess(scores(b,mean[cal],a),f,i,y)['ndcg']-ref['ndcg'])) for a in GRID]
        selected[mode]=dict(alpha=GRID[int(np.argmax(delta))],cal=delta)
    save('frozen.json',selected);waves={}
    for wave in ('fit','cal','early','late'):
        z=blocks(d) if wave=='fit' else setup(d,np.flatnonzero(d[wave]))
        rows=z['rows'];f=z['f'];i=z['i'];b=d['b'][rows];y=z['y'];zero=np.zeros_like(b)
        ref=assess(b,f,i,y,judge)
        slot_ref=float(objective(z,b,zero,[0.],0).mean())
        outcomes={};metrics={}
        for mode,(singles,mean) in cached.items():
            for name,a in [('selected',selected[mode]['alpha']),('standard',1/8),('order_dose',selected['order']['alpha'])]:
                logit=scores(b,mean[rows],a);new=assess(logit,f,i,y,judge if name=='selected' else None)
                details=compare(new,ref,y)
                if name in ('selected','standard') and mode=='order':details.update(crossing(z,new,ref))
                details.update(alpha=a,ndcg=float(new['ndcg'].mean()),
                    exact_archived_slot_delta=float(objective(z,logit,zero,[0.],0).mean()-slot_ref))
                if name in ('selected','standard'):
                    details['per_seed_delta']={str(s):float(np.mean(assess(scores(b,singles[j,rows],a),f,i,y)['ndcg']-ref['ndcg'])) for j,s in enumerate(SEEDS)}
                metrics[mode,name]=new;outcomes[f'{mode}_{name}']=details
        controls={}
        for c in ('pair_fixed','pair_raw'):
            for name in ('selected','standard','order_dose'):
                model_sel='standard' if name=='standard' else 'selected'
                controls[f'{c}_{name}']=compare(metrics['order',model_sel],metrics[c,name],y)['delta']
        waves[wave]=dict(feeds=len(z['off'])-1,candidates=len(rows),positives=int(y.sum()),baseline=float(ref['ndcg'].mean()),
            archived_slot_baseline=slot_ref,models=outcomes,delta_order_vs_control=controls)
        save('results.json',dict(calibration=selected,waves=waves))
        print(wave,[(a,outcomes[f'{a}_selected']['delta'],outcomes[f'{a}_standard']['delta']) for a in MODES],flush=True)


if __name__=='__main__':main()
