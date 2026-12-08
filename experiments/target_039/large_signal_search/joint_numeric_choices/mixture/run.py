"""Exact conditional Bernoulli mixture and independently marginalized control."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import polars as pl
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax

from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.data import load
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-joint-numeric-mixture')
MODELS={'single':(1,0),'joint':(4,0),'marginal':(4,1)}
SEED=26519


def save(name,x):
    tmp=HERE/(name+'.partial');tmp.write_text(json.dumps(x,indent=2)+'\n');os.replace(tmp,HERE/name)


def native():
    lib=WORK/'conditional.so';cpp=HERE/'conditional.cpp'
    if not lib.exists() or cpp.stat().st_mtime>lib.stat().st_mtime:
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-fPIC','-shared',str(cpp),'-o',str(lib)],check=True)
    dll=ctypes.CDLL(str(lib))
    dll.objective.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*8
    dll.forecast.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
    dll.objective.restype=None;dll.forecast.restype=None
    return dll


def ptr(*values):
    assert all(v is None or v.flags.c_contiguous for v in values)
    return [None if v is None else v.ctypes.data for v in values]


def make_data():
    data,base,fit,_=make_baseline();z=load('val');f,i,y,t=[data[k] for k in ('f','i','y','t')]
    np.testing.assert_array_equal(f,z['feed']);np.testing.assert_array_equal(i,z['item'])
    st,n=components(f);ng=len(st);ctx=z['ctx'];assert np.array_equal(ctx,np.repeat(np.arange(ng),n))
    raw=z['x'];rank=z['rank']
    tab=pl.DataFrame(dict(ctx=ctx,cat=z['cat'],**{'f'+str(k):raw[:,k] for k in range(5)}))
    intra=tab.select([((pl.col('f'+str(k)).rank('average').over('ctx','cat')-.5)/pl.len().over('ctx','cat')).alias(str(k)) for k in range(5)]).to_numpy()
    x=np.column_stack([rank,intra,raw]).astype('f8')
    x-=np.repeat(np.add.reduceat(x,st,axis=0)/n[:,None],n,axis=0)
    use=fit[st];scale=np.sqrt((np.add.reduceat(x**2,st,axis=0)[use]/n[use,None]).mean(0))
    x/=scale.clip(.025);x=np.ascontiguousarray(x.clip(-6,6))
    # A feed-level gate sees only public, pre-outcome context.
    cat=z['cat'].astype('i4');nc=max(int(cat.max()),int(z['history_cat'].max()))+1
    cg=np.bincount(ctx.astype('i8')*nc+cat,minlength=ng*nc).reshape(ng,nc).astype('f8');cg/=n[:,None]
    present=np.arange(128)<z['hlen'][:,None];hc=z['history_cat'].astype('i4')
    valid=present&(hc>=0);hcat=np.bincount((np.arange(ng)[:,None]*nc+hc)[valid],minlength=ng*nc).reshape(ng,nc).astype('f8')
    hcat/=hcat.sum(1,keepdims=True).clip(1)
    entropy=lambda a:-(a*np.log(a.clip(1e-14))).sum(1)
    bm=base-np.repeat(np.maximum.reduceat(base,st),n);pr=np.exp(bm.astype('f8'));pr/=np.repeat(np.add.reduceat(pr,st),n)
    gate=[np.log1p(n)[:,None],np.log1p(z['hlen'].astype('f8'))[:,None],entropy(cg)[:,None],entropy(hcat)[:,None],
          (cg*hcat).sum(1)[:,None],cg.max(1)[:,None],hcat.max(1)[:,None],
          np.add.reduceat(raw,st,axis=0)/n[:,None],np.add.reduceat(x[:,:5]*pr[:,None],st,axis=0)]
    # Fixed early PCA of known public buyer vector; the gate receives only 6 dimensions.
    q=z['user'].astype('f8');q/=np.linalg.norm(q,axis=1,keepdims=True).clip(1)
    center=q[use].mean(0);_,vec=np.linalg.eigh(np.cov(q[use],rowvar=False));gate.append((q-center)@vec[:,-6:])
    v=np.column_stack(gate);v=((v-v[use].mean(0))/v[use].std(0).clip(.025)).clip(-5,5)
    v=np.ascontiguousarray(np.column_stack((np.ones(ng),v)))
    grades=np.add.reduceat(y,st).astype('i4');groups=np.digitize(n,[51,120]).astype('i4');highest=int(grades[use].max())
    probs=np.stack([np.bincount(grades[use&(groups==b)],minlength=highest+1) for b in range(3)]).astype('f8')
    probs/=probs.sum(1,keepdims=True)
    discount=np.r_[1.,np.cumsum(1./np.log2(np.arange(2,highest+2)))];counts=np.ascontiguousarray(probs/discount)
    rng=np.random.default_rng(SEED+7);needle=rng.random(len(y));needle[y==0]=np.inf
    chosen=np.flatnonzero(needle==np.repeat(np.minimum.reduceat(needle,st),n))
    assert len(chosen)==ng and np.all(y[chosen]>0)
    pick=(chosen-st).astype('i4');pick[grades==1]=-1
    masks=dict(fit=fit,cal=data['prior'],early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END)
    return dict(f=f,i=i,y=y.astype('i1'),base=base.astype('f8'),x=x,v=v,st=st,n=n,ctx=ctx,pick=pick,grades=grades,grp=groups,
                masks=masks,probs=probs,counts=counts,scales=scale)


def subset(d,m):
    row=d['masks'][m];g=row[d['st']];n=d['n'][g]
    assert np.array_equal(row,np.repeat(g,d['n']))
    return dict(x=np.ascontiguousarray(d['x'][row]),v=np.ascontiguousarray(d['v'][g]),b=d['base'][row],y=d['y'][row],
                off=np.r_[0,n.cumsum()].astype('i4'),pick=d['pick'][g],grades=d['grades'][g],grp=d['grp'][g],
                counts=d['counts'],f=d['f'][row],item=d['i'][row])


def objective(s,p,w,marginal,grad=False,hold=False):
    scores=np.ascontiguousarray(s);g=len(p);pars=s.shape[1]
    ds=np.empty_like(scores) if grad else None
    dg=np.empty_like(p) if grad else None
    metrics=np.zeros((g,6),'f8')
    native_cache.objective(g,pars,marginal,int(grad),*ptr(w['off'],w['y'],w['pick'] if hold else None,scores,p,ds,dg,metrics))
    if not np.isfinite(metrics).all() or (grad and (not np.isfinite(ds).all() or not np.isfinite(dg).all())):
        raise FloatingPointError('Conditional probability DP suffered under/overflow')
    return metrics,ds,dg


def terms(q,w,K,tau):
    dx=w['x'].shape[1];theta=q[:dx*K].reshape(dx,K);gate=q[dx*K:].reshape(w['v'].shape[1],K)
    score=w['b'][:,None]*tau+w['x']@theta;prob=np.ascontiguousarray(softmax(w['v']@gate,axis=1))
    return score,prob,theta,gate


def fit(w,K,marginal,tau):
    dx=w['x'].shape[1];dv=w['v'].shape[1];n=len(w['v'])
    rng=np.random.default_rng(SEED);initial=rng.normal(0,.4,(dx,K)) if K>1 else np.zeros((dx,K))
    initial-=initial.mean(1,keepdims=True);q0=np.r_[initial.ravel(),np.zeros(dv*K)]
    record=[]
    def fun(q):
        s,p,t,g=terms(q,w,K,tau);m,dx_,dg=objective(s,p,w,marginal,True)
        # Shrink shared effects, centered expert deviations and the gate separately.
        common=t.mean(1,keepdims=True);diff=t-common
        penalty=.5*(.009*(common**2).sum()+.003*(diff**2).sum()/K+.015*(g**2).sum()/K)
        grad_t=w['x'].T@dx_/n+.009*common/K+.003*diff/K
        grad_g=w['v'].T@dg/n+.015*g/K
        return m[:,marginal].mean()+penalty,np.r_[grad_t.ravel(),grad_g.ravel()]
    loss,gg=fun(q0);direction=rng.normal(size=len(gg));direction/=np.linalg.norm(direction)
    # Targeted independent directional finite difference of the full loss.
    radius=1e-5
    numerical=(fun(q0+radius*direction)[0]-fun(q0-radius*direction)[0])/(2*radius)
    assert abs(numerical-gg@direction)<3e-7,(marginal,numerical,gg@direction)
    beg=time.monotonic()
    best=minimize(fun,q0,jac=True,method='L-BFGS-B',options=dict(maxiter=140,ftol=2e-10,gtol=2e-5,maxls=25),
                  callback=lambda q:record.append(len(record)+1))
    if not np.isfinite(best.fun) or best.fun>loss:raise RuntimeError(best.message)
    print('fit',K,marginal,best.nit,best.fun,np.max(np.abs(best.jac)),time.monotonic()-beg,flush=True)
    return best.x,dict(initial=float(loss),final=float(best.fun),iterations=best.nit,success=bool(best.success),message=str(best.message),
          max_abs_gradient=float(abs(best.jac).max()),finite_difference_error=float(abs(numerical-gg@direction)),seconds=time.monotonic()-beg)


def forecast(s,p,w):
    val=np.zeros(len(s),'f8');s=np.ascontiguousarray(s)
    native_cache.forecast(len(p),p.shape[1],w['counts'].shape[1]-1,*ptr(w['off'],w['grp'],w['counts'],s,p,val))
    assert np.isfinite(val).all() and (val>0).all()
    return val


def diagnostics(m,wh):
    multi=wh['grades']>=2
    return dict(groups=len(m),positive_rows=int(wh['grades'].sum()),multipos=int(multi.sum()),
      average_per_positive_subset_nll=float(m[:,0].mean()),marginal_positive_cross_entropy=float(m[:,1].mean()),
      multi_subset_nll=float(m[multi,0].mean()),multi_marginal_ce=float(m[multi,1].mean()),
      masked_positive_given_others_logloss=float(m[multi,2].mean()),masked_positive_ignoring_others_logloss=float(m[multi,3].mean()),
      masked_given_others_mrr=float((1/m[multi,4]).mean()),masked_ignoring_others_mrr=float((1/m[multi,5]).mean()),
      masked_given_others_top1=int((m[multi,4]==1).sum()),masked_ignoring_others_top1=int((m[multi,5]==1).sum()),
      all_feed_positive_counts=np.bincount(wh['grades']).tolist())


def main():
    global native_cache
    WORK.mkdir(exist_ok=True);native_cache=native()
    d=make_data();w={tag:subset(d,tag) for tag in d['masks']};train=w['fit']
    def temperature(v):
        p=np.ones((len(train['v']),1),'f8');m,_,_=objective(train['b'][:,None]*v,p,train,0)
        return m[:,0].mean()
    best=minimize_scalar(temperature,method='bounded',bounds=(.2,3.),options={'xatol':1e-5});tau=float(best.x)
    print('data',[(k,len(a['v']),(a['grades']>1).sum()) for k,a in w.items()],'temperature',tau,flush=True)
    fits={};zs={};allpred={};diag={}
    for name,(K,which) in MODELS.items():
        q,last=fit(train,K,which,tau);fits[name]=last;zs[name]=q
    np.savez(WORK/'models.npz',tau=tau,**zs)
    for tag,wh in w.items():
        prior_s=wh['b'][:,None]*tau;pp=np.ones((len(wh['v']),1),'f8')
        ref=forecast(prior_s,pp,wh)
        m,_,_=objective(prior_s,pp,wh,0,False,True);diag[tag]={'incumbent':diagnostics(m,wh)}
        allpred[tag]={}
        for name,(K,which) in MODELS.items():
            s,p,theta,gate=terms(zs[name],wh,K,tau);m,_,_=objective(s,p,wh,which,False,True)
            pred=forecast(s,p,wh);delta=np.log(pred/ref)
            np.save(WORK/(tag+'-'+name+'.npy'),delta);allpred[tag][name]=delta
            diag[tag][name]=dict(**diagnostics(m,wh),gate_mean=p.mean(0).tolist(),gate_entropy=float(-(p*np.log(p.clip(1e-20))).sum(1).mean()))
        print('pred',tag,flush=True)
    save('likelihood.json',dict(tau=tau,fit=fits,parameters={k:v.tolist() for k,v in zs.items()},count_distribution=d['probs'].tolist(),waves=diag))
    judge=official_scorer();grid=(0.,.125,.25,.5,1.,2.);doses={};curves={}
    variants=tuple(MODELS)+('joint_above_marginal','marginal_plus_joint')
    for tag,feats in allpred.items():feats['joint_above_marginal']=feats['joint']-feats['marginal']
    # Direct models and the joint-minus-marginal contrast each get a prior dose.
    cal=w['cal']
    def calc(a,h,tag):
        wh=w[tag];features=allpred[tag]
        if a=='marginal_plus_joint':
            adj=doses['marginal']*features['marginal']+h*features['joint_above_marginal']
        else:adj=h*features[a]
        return (wh['b']+adj).astype('f4')
    for name in variants:
        curve=[float(assess(calc(name,z,'cal'),cal['f'],cal['item'],cal['y'])['ndcg'].mean()) for z in grid]
        doses[name]=grid[int(np.argmax(curve))];curves[name]=curve
    result={}
    for tag,wh in w.items():
        base=assess(wh['b'].astype('f4'),wh['f'],wh['item'],wh['y'],judge);mult=wh['grades']>=2;rows={}
        for scenario in ('frozen','unit'):
            arms={}
            for name in variants:
                dose=doses[name] if scenario=='frozen' else 1.
                sc=calc(name,dose,tag);a=assess(sc,wh['f'],wh['item'],wh['y'],judge)
                arms[name]=a;v=a['ndcg']-base['ndcg']
                rows.setdefault(scenario,{})[name]=dict(ndcg=float(a['ndcg'].mean()),**compare(a,base,wh['y']),
                    multi_diagnostic_delta=float(v[mult].mean()),single_diagnostic_delta=float(v[~mult].mean()))
            rows[scenario]['joint_vs_marginal']=compare(arms['joint'],arms['marginal'],wh['y'])
            rows[scenario]['joint_vs_single']=compare(arms['joint'],arms['single'],wh['y'])
        result[tag]=dict(feeds=len(wh['v']),positives=int(wh['y'].sum()),rows=len(wh['y']),multipos=int(mult.sum()),baseline=float(base['ndcg'].mean()),scores=rows)
    save('official.json',dict(grid=list(grid),prior_doses=doses,prior_curves=curves,waves=result))
    print('result',doses,{k:{j:round(v['delta'],7) for j,v in r['scores']['frozen'].items()} for k,r in result.items()},flush=True)


if __name__=='__main__':main()
