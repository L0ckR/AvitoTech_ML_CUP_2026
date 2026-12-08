"""Learn an item-ID-independent bilinear metric from matched, observed two-buyer decisions."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from ..crossed_menus import WORK, counts

HERE=Path(__file__).resolve().parent
SIG=np.array([1.,-1.,1.,-1.])
RANK=16
RIDGE=.25


def normalized(raw):
    x=np.asarray(raw,'f8');return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.)


def pca(cov,sums,n):
    vals,v=np.linalg.eigh(cov/n-np.outer(sums/n,sums/n))
    return v[:,-RANK:],float(vals[-RANK:].sum()/vals.sum())


def covariances(users,items):
    cu=np.zeros((128,128));cv=np.zeros_like(cu);mu=np.zeros(128);mv=np.zeros(128);nu=nv=0
    for j in range(0,len(users),2048):
        u=normalized(users[j:j+2048,::2].reshape(-1,128));v=normalized(items[j:j+2048].reshape(-1,128))
        mu+=u.sum(0);mv+=v.sum(0);cu+=u.T@u;cv+=v.T@v;nu+=len(u);nv+=len(v)
    pu,fu=pca(cu,mu,nu);pv,fv=pca(cv,mv,nv)
    return pu,pv,(fu,fv)


def features(u,v,pu,pv):
    diag=np.einsum('nki,nki,k->ni',u,v,SIG,optimize=True)
    cross=np.einsum('nki,nkj,k->nij',u@pu,v@pv,SIG,optimize=True).reshape(len(u),-1)
    return np.column_stack([diag,cross]),diag.sum(1)


def fit():
    file=WORK/'complete-early-crossed-menu-examples.npz'
    with np.load(file) as z:
        keep=z['same_order_valid']; users=z['same_order_users'].reshape(-1,4,128)[keep]
        items=z['same_order_vectors'].reshape(-1,4,128)[keep];cosine=z['same_order_cos'][keep].sum(1)
        roster=z['same_order_roster'][keep]
    assert np.array_equal(users[:,0],users[:,1]) and np.array_equal(users[:,2],users[:,3])
    assert np.unique(roster[:,4:6]).size==2*len(roster)
    pu,pv,frac=covariances(users,items)
    x=np.empty((len(users),128+RANK*RANK),'f8');c=np.empty(len(users))
    for j in range(0,len(x),2048):
        sl=slice(j,j+2048);x[sl],c[sl]=features(normalized(users[sl]),normalized(items[sl]),pu,pv)
    np.testing.assert_allclose(c,cosine,atol=1e-12,rtol=1e-12)
    alpha=minimize_scalar(lambda a: np.logaddexp(0,-a*c).mean(),bounds=(0.,250.),method='bounded').x
    proj=(x.T@c)/(c@c);x-=c[:,None]*proj[None,:];scale=np.sqrt((x*x).mean(0)).clip(1e-9);x/=scale
    assert np.abs(x.T@c/len(c)).max()<1e-10
    rng=np.random.default_rng(401653);sign=np.ones(len(x));sign[rng.permutation(len(x))[:len(x)//2]]=-1
    out={}; metadata={}
    for arm,y in [('real',np.ones(len(x))),('sham',sign)]:
        def objective(beta):
            v=y*(alpha*c+x@beta);loss=np.logaddexp(0,-v).mean()+RIDGE*.5*np.dot(beta,beta)
            grad=x.T@(-y*expit(-v))/len(y)+RIDGE*beta
            return loss,grad
        fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-12,'gtol':1e-7})
        if not fit.success:raise RuntimeError(fit.message)
        b=fit.x/scale
        delta=np.diag(b[:128])+pu@b[128:].reshape(RANK,RANK)@pv.T-np.eye(128)*(proj@b)
        out[arm]=delta
        size=min(1024,len(x));vv=normalized(items[:size]);uu=normalized(users[:size]);raw=np.einsum('nki,nki,k->n',uu@delta,vv,SIG)
        err=float(np.max(np.abs(raw-x[:size]@fit.x)));assert err<1e-9
        metadata[arm]=dict(train_logloss=float(fit.fun),iterations=int(fit.nit),max_replay_difference=err,
            axis_norm=float(np.linalg.norm(fit.x)),train_signed_cosine_corr=float(np.corrcoef(c,x@fit.x)[0,1]))
    np.savez(WORK/'crossed-bilinear.npz',alpha=alpha,**out)
    report=dict(early_rows=int(len(keep)),all_four_vectors_observed=int(keep.sum()),train_buyers=2*len(roster),
                train_item_pairs=len(roster),unique_training_items=int(np.unique(roster[:,:2]).size),
                pca_rank=RANK,ridge=RIDGE,scale_original_cosine=float(alpha),pca_user_item_variance=frac,models=metadata,
                training_roster_sha256=hashlib.sha256(roster.tobytes()).hexdigest())
    (HERE/'training.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
    return out,float(alpha),roster


def source_check(models,alpha,roster):
    out={}
    with np.load(WORK/'crossed-menu-examples.npz') as z:
        for tag in ('all','nearby','nearby_same_order'):
            r=z[tag+'_roster'];u=z[tag+'_users'].reshape(-1,4,128);v=z[tag+'_vectors'].reshape(-1,4,128);valid=z[tag+'_valid'];c=z[tag+'_cos'].sum(1)
            assert not np.intersect1d(r[:,4:],roster[:,4:]).size
            scores={'cosine':alpha*c};pop=np.unique(roster[:,:2]);cold=~np.isin(r[:,:2],pop).any(1)
            for arm,m in models.items():
                residual=np.empty(len(r),'f8')
                for j in range(0,len(r),2048):
                    sl=slice(j,j+2048);residual[sl]=np.einsum('nki,nki,k->n',normalized(u[sl])@m,normalized(v[sl]),SIG)
                scores[arm]=scores['cosine']+residual
            row={}
            for part,mask in [('all',np.ones(len(r),bool)),('vectors_observed',valid),('neither_exact_id_seen_in_early_matched_pairs',cold)]:
                agg={k:counts(vv[mask]) for k,vv in scores.items()};agg['size']=int(mask.sum())
                for ref in ('cosine','sham'):
                    a,b=scores['real'][mask],scores[ref][mask]
                    agg['real_minus_'+ref]=dict(corrected=int(((a>0)&(b<0)).sum()),broke=int(((a<0)&(b>0)).sum()),accuracy_difference=float(agg['real']['accuracy']-agg[ref]['accuracy']) if len(a) else None)
                row[part]=agg
            out[tag]=row
    (HERE/'held.json').write_text(json.dumps(out,indent=2)+'\n');print({k:{m:v['all'][m] for m in ('size','real','cosine','sham')} for k,v in out.items()},flush=True)

if __name__=='__main__':
    models,alpha,roster=fit();source_check(models,alpha,roster)
