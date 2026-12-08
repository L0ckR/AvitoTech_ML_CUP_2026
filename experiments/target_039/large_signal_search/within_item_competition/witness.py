"""Conditional item-matched choice. Train nuisance, actual-competition and pair-swapped controls on unseen-ID folds."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest
from .dataset import WORK,HERE,hashed,FIELDS


def matrices(d):
    v=lambda k:d[k].to_numpy().astype(float)
    u=v('utility');hist=v('recent_cos');z=v('buyer_cos');catn=v('log_category_n');gn=np.expm1(catn)
    base=np.column_stack([np.log1p(v('pos')),np.log1p(v('size')),u,u**2,hist,hist**2,z,z*hist,*[v(x) for x in FIELDS],catn,v('global_mean'),v('global_max')-u,v('mean_similarity')])
    n=[np.expm1(v(f'logn{k}')) for k in range(4)];global_u=v('global_mean');mx=np.maximum(v('max2'),v('max3'))
    # Separate the number of close competitors from how well those listings suit this buyer.
    c=[v('nearest_cos'),(n[2]+n[3])/(gn+1),(n[3])/(gn+1),np.log1p(n[2]+n[3]),np.log1p(n[3])]
    for k in range(4):
        has=n[k]>0
        for val in [v(f'mean{k}')-global_u,v(f'max{k}')-u,v(f'max{k}')-v('global_max'),v(f'above{k}'),v(f'above{k}')*np.log1p(n[k])]:c.append(val*has)
    c.extend([(mx-u).clip(0,2.5)*((n[2]+n[3])>0),(v('max3')-u).clip(0,2.5)*(n[3]>0)])
    strong=((v('above2')*n[2]+v('above3')*n[3])>.5)
    return base,np.column_stack(c),strong


def fit(b,c,pairs,arm,seed):
    l,r=pairs.T;xb=b[l]-b[r];xc=c[l]-c[r]
    # Swap competitor descriptions only. Each placebo still has one original buyer, own position and focal ID.
    rng=np.random.default_rng(seed);sign=np.where(rng.integers(2,size=len(l)),1.,-1.)
    if arm=='control':xc=xc*sign[:,None]
    X=xb if arm=='base' else np.column_stack([xb,xc]);scale=np.sqrt(np.mean(X**2,axis=0)).clip(.01);X=X/scale
    def obj(w):
        g=X@w;return np.logaddexp(0,-g).mean()+.0075*np.dot(w,w),-X.T@expit(-g)/len(g)+.015*w
    fitted=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-11,'gtol':1e-7,'maxiter':200});assert fitted.success
    return fitted.x/scale


def edge_stat(z):
    return {'win':float(np.mean((z>0)+.5*(z==0))), 'nll':float(np.logaddexp(0,-z).mean()),'mean_edge':float(z.mean())}


def result():
    d=pl.read_parquet(WORK/'pair-sources.parquet');pairs=dict(np.load(WORK/'pairs.npz'));b,c,strong=matrices(d);ids=d['item_id'].to_numpy();user=d['user_id'].to_numpy();fold=(hashed(ids)>>5)%2;out={};weights={}
    for condition in ('all','later','other_category_later'):
        train=pairs[condition+'_fit'];ev=pairs[condition+'_held'];scores={k:np.empty(len(ev)) for k in ['base','real','control','real_with_swapped_rival','competition_only']};w_by_arm={k:[] for k in ('base','real','control')}
        l,r=ev.T;rng=np.random.default_rng(211998);sign=np.where(rng.integers(2,size=len(l)),1.,-1.)
        for k in (0,1):
            tri=train[fold[train[:,0]]!=k];x=fold[l]==k;left,right=l[x],r[x];db=b[left]-b[right];dc=c[left]-c[right]
            assert not np.intersect1d(ids[tri[:,0]],ids[left]).size and not np.intersect1d(user[tri.ravel()],user[ev[x].ravel()]).size
            for arm in ('base','real','control'):
                w=fit(b,c,tri,arm,2022+k);w_by_arm[arm].append(w.tolist());pred=db@w[:b.shape[1]]
                if arm!='base':pred+=dc@w[b.shape[1]:]
                scores[arm][x]=pred
                if arm=='real':
                    scores['competition_only'][x]=dc@w[b.shape[1]:];scores['real_with_swapped_rival'][x]=db@w[:b.shape[1]]+sign[x]*(dc@w[b.shape[1]:])
        discord=strong[l]!=strong[r];wins=int((~strong[l[discord]]).sum());tr=strong[l[discord]].size
        stats={k:edge_stat(v) for k,v in scores.items()};base=scores['base'];real=scores['real'];changed=((base>0)!=(real>0));fixed=int(((real>0)&(base<=0)).sum());broken=int(((real<=0)&(base>0)).sum())
        out[condition]=dict(fit=len(train),held=len(ev),independent_ids=len(np.unique(ids[l])),strong_rival_discordances=tr,positive_without_strong_rival=wins,expected_half=tr/2,sign_p=float(binomtest(wins,tr,.5).pvalue),witness=stats,fixed_vs_base=fixed,broken_vs_base=broken,fit_weights='weights.npz')
        for a,v in w_by_arm.items():weights[condition+'_'+a]=np.asarray(v)
    np.savez(WORK/'weights.npz',**weights);(HERE/'witness.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)

if __name__=='__main__':result()
