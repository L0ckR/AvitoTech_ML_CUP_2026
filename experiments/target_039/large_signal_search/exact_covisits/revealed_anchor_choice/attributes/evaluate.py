"""Signed source and set-conditional target calibration for per-anchor numeric attributes."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ....sequential_transducer.context_readout.fit import make_baseline
from ....supervised_item_identity.crossed_categories.numeric_transfer.fit import nuisance
from ....supervised_item_identity.crossed_context.run import accuracy
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ..fit import ARMS,SETS,load
from .fit import WORK,attributes,report


def fit_pair(x,offset,mass):
    def obj(b):
        logits=offset+x@b
        return float(mass@np.logaddexp(0.,-logits)+.05*(b@b)),x.T@(-mass*expit(-logits))+.1*b
    opt=minimize(obj,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':1e-8})
    assert np.isfinite(opt.fun) and np.linalg.norm(opt.jac,np.inf)<1e-6
    return opt.x


def margins(x):
    s=x.reshape(-1,4,*x.shape[1:])
    return s[:,0]-s[:,1]+s[:,2]-s[:,3]


def design():
    spec={'real':(0,[0,1]),'permuted':(1,[0,1]),'flip':(2,[0,1]),
          'global_only':(0,[0]),'same_only':(0,[1])}
    return spec


def source():
    data={}
    for name in SETS[:-1]:
        z=load(name)
        with np.load(WORK/(name+'.npz')) as x:rows=x['rows'];vals=x['values'];cov=x['coverage']
        p=z['pos'][rows].astype('f8');n=z['size'][rows];raw=attributes(z['x'][rows],z['rank'][rows])
        ctx=margins(np.column_stack([raw,np.log1p(p),1./np.log2(p+2),p/n,p<3,p<10,p<30,z['user_cos'][rows]]))
        data[name]=(ctx,margins(vals.astype('f8')),cov.reshape(-1,4,2))
    early=[data[n] for n in SETS[:2]];mass=np.concatenate([np.full(len(e[0]),.5/len(e[0])) for e in early])
    x=np.concatenate([e[1] for e in early]);ctx=np.concatenate([e[0] for e in early])
    b=nuisance(ctx,mass);off=ctx@b
    scale=np.sqrt(mass@(x[:,0]**2)).clip(1e-8)
    weights={};direct={}
    for k,(arm,ix) in design().items():
        xx=x[:,arm][:,ix]/scale[ix]
        weights[k]=fit_pair(xx,off,mass);direct[k]=fit_pair(xx,0.,mass)
    out={}
    for name,(fx,values,cov) in data.items():
        off=fx@b;v=values/scale
        logits={'nuisance':off};standalone={}
        for k,(arm,ix) in design().items():
            probe=v[:,arm][:,ix]
            logits[k]=off+probe@weights[k];standalone[k]=probe@direct[k]
            if arm:logits[k+'_fixed']=off+probe@weights['real']
        def stats(m):
            return {**accuracy(m),'logloss':float(np.logaddexp(0,-m).mean())}
        panels={}
        for tag,mask in [('all',np.ones(len(off),bool)),('both_buyers_with_same_category_anchor',
                           (cov[:,:2,1].max(1)>0)&(cov[:,2:,1].max(1)>0))]:
            if mask.any():panels[tag]=dict(n=int(mask.sum()),offset_models={k:stats(m[mask]) for k,m in logits.items()},
                                          standalone={k:stats(m[mask]) for k,m in standalone.items()})
        out[name]=dict(panels=panels)
    report('source.json',dict(weights={k:v.tolist() for k,v in weights.items()},
           standalone_weights={k:v.tolist() for k,v in direct.items()},rms=scale.tolist(),offset=b.tolist(),results=out))
    print('source',weights['real'],{n:[round(r['panels']['all']['offset_models'][k]['accuracy'],5) for k in ('nuisance','real','permuted_fixed','flip_fixed')] for n,r in out.items()},flush=True)


def distribution(v,st,n):
    x=v-np.repeat(np.maximum.reduceat(v,st),n)
    e=np.exp(x);d=np.add.reduceat(e,st)
    return e/np.repeat(d,n),x,np.log(d)


def fit_slate(f,y,b,x):
    st,n=components(f);teacher=distribution(b,st,n)[0];total=np.add.reduceat(y,st)
    label=.75*y/np.repeat(total,n)+.25*teacher
    def obj(w):
        p,xlog,ld=distribution(b+x@w,st,n)
        return float((ld.sum()-label@xlog)/len(st)+.05*(w@w)),x.T@(p-label)/len(st)+.1*w
    opt=minimize(obj,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':5e-8})
    assert np.isfinite(opt.fun) and np.linalg.norm(opt.jac,np.inf)<1e-6
    return opt.x


def target():
    d,b,fit,_=make_baseline();f,i,y,t=(d[k] for k in ('f','i','y','t'));b=b.astype('f8')
    z=load('val')
    with np.load(WORK/'val.npz') as ar:
        np.testing.assert_array_equal(ar['rows'],np.arange(len(f)));x=ar['values'].astype('f8');cov=ar['coverage']
    np.testing.assert_array_equal(f,z['feed']);np.testing.assert_array_equal(i,z['item'])
    st,n=components(f)
    x-=np.repeat(np.add.reduceat(x,st,axis=0)/n[:,None,None],n,axis=0)
    scale=np.sqrt((np.add.reduceat(x[:,0]**2,st,axis=0)[fit[st]]/n[fit[st],None]).mean(0)).clip(1e-8)
    x/=scale
    weights={name:fit_slate(f[fit],y[fit],b[fit],x[fit,arm][:,ix]) for name,(arm,ix) in design().items()}
    masks=dict(fit=fit,intermediate=d['prior'],early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END)
    judge=official_scorer();out={}
    for name,m in masks.items():
        base=assess(b[m].astype('f4'),f[m],i[m],y[m],judge)
        scores={};results={}
        for k,(arm,ix) in design().items():
            for variant,w in [(k,weights[k])]+([(k+'_fixed',weights['real'])] if arm else []):
                score=(b[m]+x[m,arm][:,ix]@w).astype('f4')
                v=assess(score,f[m],i[m],y[m],judge)
                results[variant]=v
                scores[variant]=dict(ndcg=float(v['ndcg'].mean()),**compare(v,base,y[m]))
        panels={}
        for ref in ('permuted_fixed','flip_fixed','permuted','flip'):
            panels[ref]=compare(results['real'],results[ref],y[m])
        g,_=components(f[m])
        out[name]=dict(feeds=len(g),candidates=int(m.sum()),baseline=float(base['ndcg'].mean()),scores=scores,paired=panels,
          feeds_same_branch_covered=int((np.maximum.reduceat(cov[m,1],g)>0).sum()),positive_rows_same_branch_covered=int(((y[m]>0)&(cov[m,1]>0)).sum()))
    report('target.json',dict(weights={k:v.tolist() for k,v in weights.items()},unit_rms=scale.tolist(),waves=out))
    print('target',weights['real'],{k:[round(item['scores'][q]['delta'],7) for q in ('real','global_only','same_only','permuted_fixed','flip_fixed')] for k,item in out.items()},flush=True)


if __name__=='__main__':source();target()
