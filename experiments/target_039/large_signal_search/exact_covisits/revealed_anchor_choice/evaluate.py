"""Frozen source and official feed-level comparisons for revealed anchor choice."""
import json

import numpy as np
from scipy.optimize import minimize_scalar

from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.crossed_categories.numeric_transfer.fit import nuisance
from ...supervised_item_identity.crossed_context.run import accuracy
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from .fit import ARMS,HERE,WORK,SETS,load,report,read,PAIRS

GRID=np.array([0,.01,.02,.04,.08,.16,.32,.64,1.])


def source():
    panels={}
    users=read(PAIRS,'uid')[read(PAIRS,'ctx')[np.load(WORK/'donor-rows.npy')]]
    for name in SETS[:-1]:
        z=load(name)
        with np.load(WORK/(name+'.npz')) as archive:
            rows=archive['rows'];cover=archive['coverage'];val=archive['values']
        active=np.unique(z['uid'][z['ctx'][rows]])
        assert np.intersect1d(users,active).size==0
        p=z['pos'][rows].astype('f8')
        f=np.column_stack([np.log1p(p),1/np.log2(p+2),p/z['size'][rows],p<3,p<10,p<30,z['user_cos'][rows]])
        def margin(v):
            x=v.reshape(-1,4,v.shape[1]);return x[:,0]-x[:,1]+x[:,2]-x[:,3]
        panels[name]=(margin(f),margin(val.astype('f8')),cover.reshape(-1,4).max(1))
    early=[panels[k] for k in SETS[:2]]
    w=np.concatenate([np.full(len(v[0]),.5/len(v[0])) for v in early])
    x=np.concatenate([v[0] for v in early]);a=np.concatenate([v[1] for v in early])
    b=nuisance(x,w);off=x@b
    rms=max(1e-8,np.sqrt(w@(a[:,0]**2)))
    def loss(amp):
        return w@np.logaddexp(0.,-(off+a[:,0]*(amp/rms)))+.05*amp**2
    fit=minimize_scalar(loss,method='bounded',bounds=(0,2),options=dict(xatol=1e-10))
    amp=fit.x if loss(fit.x)<loss(0) else 0.
    results={}
    for name,(x,vals,cover) in panels.items():
        d={'nuisance':x@b}
        for i,k in enumerate(ARMS):
            d[k]=vals[:,i]
            d['plus_'+k]=d['nuisance']+vals[:,i]*(amp/rms)
        def check(v):
            return {**accuracy(v),'log_loss':float(np.logaddexp(0,-v).mean())}
        results[name]=dict(quartets=len(x),coverage=float((cover>0).mean()),scores={k:check(v) for k,v in d.items()},
                           source_buyers_disjoint=True,covered_only={k:check(v[cover>0]) for k,v in d.items()})
    report('source.json',dict(amp=amp,rms=rms,beta=b.tolist(),train_held_buyers=True,results=results))
    print('source',amp,{k:[round(v['scores'][s]['accuracy'],5) for s in ARMS] for k,v in results.items()},flush=True)


def target():
    d,base,old,_=make_baseline()
    f,i,y,t=(d[k] for k in ('f','i','y','t'));base=np.asarray(base,'f4')
    z=load('val')
    with np.load(WORK/'val.npz') as arch:
        np.testing.assert_array_equal(arch['rows'],np.arange(len(f))); vals=arch['values'].astype('f8');coverage=arch['coverage']
    np.testing.assert_array_equal(f,z['feed']);np.testing.assert_array_equal(i,z['item'])
    st,sz=components(f)
    vals-=np.repeat(np.add.reduceat(vals,st,axis=0)/sz[:,None],sz,axis=0)
    rms=float(np.sqrt((np.add.reduceat(vals[:,0]**2,st)[old[st]]/sz[old[st]]).mean()))
    vals/=rms
    judge=official_scorer()
    choices=[]
    for alpha in GRID:
        scores=(base[old].astype('f8')+alpha*vals[old,0]).astype('f4')
        choices.append(float(assess(scores,f[old],i[old],y[old])['ndcg'].mean()))
    alpha=GRID[np.argmax(choices)]
    masks={'fit':old,'intermediate':d['prior'],'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    out={}
    for name,mask in masks.items():
        yy=y[mask];ref=assess(base[mask],f[mask],i[mask],yy,judge)
        s0,n0=components(f[mask]);ff=coverage[mask][s0]
        scores={}
        for j,arm in enumerate(ARMS):
            sc=(base[mask].astype('f8')+alpha*vals[mask,j]).astype('f4')
            res=assess(sc,f[mask],i[mask],yy,judge)
            scores[arm]=dict(ndcg=float(res['ndcg'].mean()),**compare(res,ref,yy))
        out[name]=dict(feeds=len(s0),rows=len(yy),base=float(ref['ndcg'].mean()),coverage_feeds=int((ff>0).sum()),
                       coverage_positives=int(((yy>0)&(coverage[mask]>0)).sum()),median_known_anchors=float(np.median(ff)),
                       scores=scores)
    # A fixed one-step perturbation quantifies what an alpha=0 decision suppresses.
    diagnostic={}
    for name in ('intermediate','early','late'):
        m=masks[name];ref=assess(base[m],f[m],i[m],y[m])
        diagnostic[name]={}
        for j,arm in enumerate(ARMS):
            sc=(base[m].astype('f8')+.04*vals[m,j]).astype('f4')
            res=assess(sc,f[m],i[m],y[m])
            diagnostic[name][arm]=compare(res,ref,y[m])
    report('target.json',dict(grid=GRID.tolist(),old_ndcg=choices,alpha=float(alpha),rms=rms,official=out,descriptive_fixed_point04=diagnostic))
    print('target',alpha,{k:[round(x['scores'][a]['delta'],7) for a in ARMS] for k,x in out.items()},flush=True)


if __name__=='__main__':
    if not json.loads((HERE/'bank.json').read_text()).get('nuisance_refit_only_on_selected_donors'):
        raise ValueError('The donor-disjoint nuisance fit is required.')
    source();target()
