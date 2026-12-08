"""Fit a single conditional numeric choice effect at equal same/cross-category mass."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ...crossed_context import run as core
from ...crossed_context.fields import features, WIDTH, WORK as SAME
from ...model import digest,save_json
from ..build import WORK as CROSS

HERE=Path(__file__).resolve().parent
OUT=CROSS/'numeric-transfer'


def same(name):
    with np.load(SAME/f'{name}.npz') as z:
        return z['diff'].astype('f8'),z['nu'].astype('f8')


def cross(name):
    with np.load(CROSS/f'{name}.npz') as z:
        p=z['pos'].astype('f8');size=z['size'];cos=z['cos'].astype('f8');rows=len(p)
        h=features(z['x'].reshape(-1,5),z['rank'].reshape(-1,5),size.ravel()).reshape(rows,4,WIDTH)
        nuance=np.stack((np.log1p(p),1/np.log2(p+2),p/size,(p<3).astype('f8'),(p<10).astype('f8'),(p<30).astype('f8'),cos),axis=-1)
        return (h[:,::2]-h[:,1::2]).astype('f8'),nuance[:,::2]-nuance[:,1::2]


def solve(data,offset,row_weight,C,keep,ridge):
    if not keep.any():return np.zeros(data.shape[1])
    np.testing.assert_allclose(row_weight.sum(),1.,atol=1e-12,rtol=0)
    dx=data[:,keep];cov=C[keep][:,keep]
    scale=np.maximum(np.sqrt(row_weight@np.square(dx)),np.sqrt(np.diag(cov))).clip(1e-5)
    design=dx/scale;penalty=np.eye(len(scale))+cov/(scale[:,None]*scale[None,:])
    def objective(beta):
        logit=offset+design@beta;reg=ridge*(penalty@beta)
        risk=float(row_weight@np.logaddexp(0,-logit)+.5*beta@reg)
        grad=design.T@(-row_weight*expit(-logit))+reg
        return risk,grad
    fit=minimize(objective,np.zeros(len(scale)),jac=True,method='L-BFGS-B',options={'gtol':2e-8,'ftol':1e-13,'maxiter':240})
    if not fit.success or np.linalg.norm(fit.jac,np.inf)>1e-5:raise ValueError(fit.message)
    result=np.zeros(data.shape[1]);result[keep]=fit.x/scale;return result


def nuisance(ctx,weights):
    n=ctx.shape[1];return solve(ctx,0.,weights,np.zeros((n,n)),np.ones(n,bool),.025)


def overlaps():
    with np.load(SAME.parent/'complete-early-crossed-menu-examples.npz') as src:s=src['same_order_roster'][:,4:].ravel()
    with np.load(CROSS/'early-all.npz') as src:c=src['uid'].ravel()
    early=np.union1d(s,c)
    with np.load(SAME.parent/'crossed-menu-examples.npz') as src:later=np.concatenate([src[k+'_roster'][:,4:].ravel() for k in ('all','nearby','nearby_same_order')])
    for name in ('late-all','late-near'):
        with np.load(CROSS/f'{name}.npz') as src:later=np.r_[later,src['uid'].ravel()]
    assert np.unique(s).size==len(s) and np.unique(c).size==len(c) and not np.intersect1d(early,later).size
    return dict(early_same_buyers=len(s),early_cross_buyers=len(c),early_shared_buyers=len(np.intersect1d(s,c)),unique_early_buyers=len(early),unique_late_buyers=len(np.unique(later)),train_eval_buyer_overlap=0)


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    a=same('train');b=cross('early-all');sizes=[len(a[0]),len(b[0])];mass=np.r_[np.full(sizes[0],.5/sizes[0]),np.full(sizes[1],.5/sizes[1])]
    dx=np.concatenate([a[0],b[0]]);nu=np.concatenate([a[1],b[1]]);d=dx.sum(1);ctx=nu.sum(1)
    cov=np.load(SAME/'source-moment.npy');assert cov.shape==(WIDTH,WIDTH) and np.linalg.eigvalsh(cov).min()>-1e-7
    support=[(np.abs(xx[0].sum(1))>1e-6).sum(0) for xx in (a,b)];keep=(support[0]+support[1])>=100
    b0=nuisance(ctx,mass);off=ctx@b0
    rng=np.random.default_rng(65773);flip=[]
    for size in sizes:
        v=np.ones(size);v[rng.permutation(size)[:size//2]]=-1;flip.append(v)
    flip=np.concatenate(flip);personal=solve(d,off,mass,cov,keep,.1);sham=solve(d*flip[:,None],off,mass,cov,keep,.1)
    alt_n=nu.reshape(-1,nu.shape[-1]);alt_w=np.repeat(mass/2,2);alt0=nuisance(alt_n,alt_w);ordinary=solve(dx.reshape(-1,WIDTH),alt_n@alt0,alt_w,cov,keep,.1)
    k=keep.copy();k[2::5]=False;no3=solve(d,off,mass,cov,k,.1)
    with np.load(SAME/'stability/weights.npz') as old:sameonly=old['personal']
    arms={'personal':personal,'sham':sham,'ordinary':ordinary,'no_f3':no3,'same_only':sameonly}
    np.savez(OUT/'weights.npz',**arms)
    scores={}
    for name,subset in [('early_same',a),('early_cross',b),*((f'late_same_{k}',same(k)) for k in ('all','nearby','same_order')),*((f'late_cross_{k}',cross('late-'+k)) for k in ('all','near'))]:
        field=subset[0].sum(1);nui=subset[1].sum(1);offset=nui@b0;cos=nui[:,-1]*b0[-1]; s={'cosine':cos,'nuisance':offset}
        for tag,beta in arms.items():
            extra=field@beta;s[tag]=extra;s['cos_plus_'+tag]=cos+extra;s['nuisance_plus_'+tag]=offset+extra
        scores[name]={k:core.accuracy(v) for k,v in s.items()};scores[name]['pairs']=len(field)
        for ref in ('nuisance','nuisance_plus_sham','nuisance_plus_no_f3'):
            w=s['nuisance_plus_personal'];v=s[ref];scores[name]['real_minus_'+ref]=dict(corrected=int(((w>0)&(v<0)).sum()),broke=int(((w<0)&(v>0)).sum()),delta=float(scores[name]['nuisance_plus_personal']['accuracy']-scores[name][ref]['accuracy']))
    save_json(HERE/'source.json',dict(training=sizes,mass=[.5,.5],buyers=overlaps(),ridge=.1,
              supported_columns=np.flatnonzero(keep).tolist(),nonzero_by_stratum=[s.tolist() for s in support],
              source_moment_sha256=digest(SAME/'source-moment.npy'),matrix_sha256=digest(OUT/'weights.npz'),
              single_row_rms={k:float(np.sqrt(v@cov@v)) for k,v in arms.items()},scores=scores))
    print('source',sizes,'nonzero f3',[int(s[2]) for s in support],{k:[round(v[t]['accuracy'],4) for t in ('nuisance','nuisance_plus_personal','nuisance_plus_sham')] for k,v in scores.items()},flush=True)

if __name__=='__main__':train()
