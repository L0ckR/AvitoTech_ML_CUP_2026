"""Select a fixed-budget alternative from all display logs without accessing click labels."""
import hashlib
import json

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import norm

from .panel import CELL, FLAT, OUT, SEED, standardize

PILOT, BUDGET, ARM = 32768, 630241, 160000
GAPS = [0., .015, .035, .065, .10, .15, .25, .4]


def fit_posterior(z, gap):
    x = z.clip(-20, 30)
    g = np.digitize(gap, GAPS, right=True)
    pi, mu, sigma = .25, max(1., np.quantile(x, .78)), 2.
    ratio = np.zeros(9)
    for _ in range(60):
        prob = expit(np.log(pi/(1-pi)) + norm.logpdf(x) - norm.logpdf(x, mu, sigma) + ratio[g])
        a = np.bincount(g, weights=prob, minlength=9) + 5
        b = np.bincount(g, weights=1-prob, minlength=9) + 5
        ratio = np.log(a/a.sum()) - np.log(b/b.sum())
        pi = np.clip(prob.mean(), .025, .85)
        mu = max(.8, np.average(x, weights=1-prob))
        sigma = np.clip(np.average((x-mu)**2, weights=1-prob)**.5, .85, 8.)
    return pi, mu, sigma, ratio


def build():
    meta = pl.read_parquet(FLAT/'train/feeds.parquet')
    users, sizes, offsets = [meta[k].to_numpy().astype('i8') for k in ('user_id','M','cand_off')]
    excluded = np.concatenate([pl.read_parquet(FLAT/s/'feeds.parquet', columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')])
    eligible = np.flatnonzero(~np.isin(users, np.unique(excluded[excluded>0])))
    rng = np.random.default_rng(SEED+712)
    pilot = np.sort(rng.choice(eligible, PILOT, replace=False))
    flat = lambda key: np.load(FLAT/'train'/f'cand_{key}.npy', mmap_mode='r')
    nums = [flat(f'f{i}') for i in range(1,6)]
    pos = flat('pos')
    def variables(ids):
        n = sizes[ids]
        start = np.cumsum(n)-n
        group = np.repeat(np.arange(len(ids)),n)
        if ids[-1]-ids[0]+1 == len(ids):
            row = slice(offsets[ids[0]], offsets[ids[-1]]+n[-1])
        else:
            row = np.arange(n.sum()) + (offsets[ids]-start)[group]
        x = standardize(np.column_stack([v[row] for v in nums]),start,n,group)
        x = np.column_stack((x, np.abs(x), x[:,0]*x[:,2], x[:,1]*x[:,4], x[:,0]*x[:,4]))
        q = pos[row].astype('i4')
        y = -standardize(q[:,None],start,n,group)[:,0]
        return x, y, start, n, 1-n/(1+np.maximum.reduceat(q,start))
    mat, rhs = np.zeros((13,13)), np.zeros(13)
    for j in range(0,len(pilot),512):
        x,y,*_ = variables(pilot[j:j+512])
        mat += x.T@x
        rhs += x.T@y
    coef = np.linalg.solve(mat+100*np.eye(len(rhs)),rhs).astype('f4')
    z = np.empty(len(users),'f4')
    gaps = np.empty_like(z)
    for j in range(0,len(users),2048):
        ids = np.arange(j,min(j+2048,len(users)))
        x,y,start,n,gap = variables(ids)
        s = x@coef
        z[ids] = np.add.reduceat(s*y,start) * np.sqrt((n-1)/(np.add.reduceat(s*s,start)*np.add.reduceat(y*y,start)).clip(1e-8))
        gaps[ids] = gap
        if j%524288==0: print('screen',j,len(users),flush=True)
    cell = np.digitize(sizes,CELL)
    prob = np.empty(len(users),'f4')
    mixture = {}
    for k in np.unique(cell):
        ii = pilot[cell[pilot]==k]
        pi,mu,sigma,ratio = fit_posterior(z[ii],gaps[ii])
        mask = cell==k
        x = z[mask].clip(-20,30)
        prob[mask] = expit(np.log(pi/(1-pi)) + norm.logpdf(x)-norm.logpdf(x,mu,sigma) + ratio[np.digitize(gaps[mask],GAPS,right=True)])
        mixture[str(k)] = dict(pi=float(pi),mu=float(mu),sigma=float(sigma),pilot=len(ii))
    if not np.isfinite(prob).all(): raise ValueError('Nonfinite exploration probabilities')
    # Both comparison arms belong to a single manifest. Match their slate-length histograms.
    uniform = np.sort(rng.choice(eligible,ARM,replace=False))
    adapted = []
    for k in np.unique(cell[uniform]):
        pool = eligible[cell[eligible]==k]
        w = .015 + prob[pool].astype('f8')**3
        adapted.extend(rng.choice(pool,(cell[uniform]==k).sum(),replace=False,p=w/w.sum()))
    adapted = np.sort(adapted)
    must = np.union1d(np.union1d(pilot,uniform),adapted)
    remaining = np.setdiff1d(eligible,must)
    w = .07 + prob[remaining].astype('f8')**2
    roster = np.sort(np.r_[must,rng.choice(remaining,BUDGET-len(must),replace=False,p=w/w.sum())])
    if len(roster)!=len(np.unique(roster)) or len(roster)!=BUDGET: raise ValueError('Panel budget')
    rel = lambda a: np.searchsorted(roster,a)
    assert np.array_equal(roster[rel(adapted)],adapted)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez(OUT/'global-panel.npz',roster=roster,pilot=rel(pilot),uniform=rel(uniform),adapted=rel(adapted),
             joint=rel(np.union1d(adapted,uniform)),prob=prob[roster])
    info = dict(available=len(users),eligible=len(eligible),pilot=len(pilot),panel=len(roster),arm=ARM,
                roster_sha256=hashlib.sha256(roster.astype('<i8').tobytes()).hexdigest(),
                pilot_sha256=hashlib.sha256(pilot.astype('<i8').tobytes()).hexdigest(),
                pilot_order_features=['f1..f5','abs(z_f1..z_f5)','z1*z3','z2*z5','z1*z5'],
                supervised_clicks_used_for_screen=0,coefficients=coef.tolist(),mixture=mixture,
                mean_probability={key:float(prob[ids].mean()) for key,ids in [('roster',roster),('uniform',uniform),('adapted',adapted)]})
    (OUT/'global-panel.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)

if __name__=='__main__': build()
