"""Fit first-choice temperature on early labels alone; retained candidate scores never change."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize_scalar
from ..data import WORK as SOURCE, ARCHIVE
from .....metric_calibrated_training.policy.method import segment_indices

HERE=Path(__file__).parent
WORK=SOURCE/'anchor-prior'
NAMES=('unit','calibrated','multi','length','uniform','top1')


def save(k,v):
    (HERE/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def group(sz):
    return np.digitize(sz,[51,120])


def probs(b,beta):
    xx=beta*(b-b.max());z=np.exp(xx)
    return z/z.sum()


def rates(beta,ns):
    return np.array((1.,beta['all'],beta['multi'],beta['length'][group(ns)],0.),dtype='f8')


def priors(base,ids,beta):
    p=np.stack([probs(base,r) for r in rates(beta,len(ids))])
    top=np.lexsort((ids,-base))[:2]
    row=np.zeros(len(ids));row[top[0]]=1
    return np.vstack((p,row)),top


def fit():
    d=dict(np.load(ARCHIVE));off=d['off'];b=d['b'].astype('f8');y=d['y']
    npos=np.add.reduceat(y,off[:-1]);sz=np.diff(off)
    def fit_temp(mask,center=None):
        rr,oo=segment_indices(off,np.flatnonzero(d['fit']&mask));sizes=np.diff(oo)
        bb=b[rr];yy=y[rr];mx=np.repeat(np.maximum.reduceat(bb,oo[:-1]),sizes);zz=bb-mx
        yymean=np.add.reduceat(yy*zz,oo[:-1])/np.add.reduceat(yy,oo[:-1])
        def fun(beta):
            ce=(np.log(np.add.reduceat(np.exp(beta*zz),oo[:-1]))-beta*yymean).mean()
            return ce+(0 if center is None else .075*(beta-center)**2)
        res=minimize_scalar(fun,bounds=(0.,16.),method='bounded',options={'xatol':1e-11})
        return float(res.x)
    beta={'all':fit_temp(npos>=1),'multi':fit_temp(npos>=2)}
    beta['length']=[fit_temp(group(sz)==j,beta['all']) for j in range(3)]
    beta['fit_count']={'all':int(sum(d['fit'])),'multi':int(sum(d['fit']&(npos>=2))),
                       'length':[int(sum(d['fit']&(group(sz)==j))) for j in range(3)]}
    save('temperatures',beta);return beta


def metrics(beta):
    d=dict(np.load(ARCHIVE));off=d['off'];b=d['b'].astype('f8');i=d['i'];y=d['y']
    old=np.load(SOURCE/'val.npz');valid=old['valid'];seed=old['seed']
    output={}
    for tag in ('fit','cal','early','late'):
        samples=[]
        for j in np.flatnonzero(d[tag]):
            rr=np.arange(off[j],off[j+1]);truth=y[rr].astype(bool);np_=int(truth.sum());assert np_>0
            prior,top=priors(b[rr],i[rr],beta)
            rank=np.lexsort((i[rr],-b[rr]))[:16]
            with np.errstate(divide='ignore'):ce=-np.mean(np.log(prior[:,truth]),axis=1)
            mass=prior[:,truth].sum(1)
            actual=prior[:,seed[j]-off[j]] if valid[j] else np.zeros(len(NAMES))
            samples.append((np_>=2,valid[j],np.column_stack((ce,mass,mass/np_,prior[:,rank].sum(1),prior[:,top[0]],1/(prior**2).sum(1),actual))))
        multi=np.array([r[0] for r in samples]);ora=np.array([r[1] for r in samples]);values=np.stack([r[2] for r in samples])
        output[tag]={}
        for nm,sel in [('all',np.ones(len(ora),bool)),('multi',multi),('matched_oracle',ora)]:
            z=values[sel]
            output[tag][nm]={'feeds':len(z),'prior':{}}
            for ar,k in enumerate(NAMES):
                m=z[:,ar].mean(0)
                output[tag][nm]['prior'][k]=dict(ce=float(m[0]) if np.isfinite(m[0]) else 'infinity',
                    observed_positive_mass=float(m[1]),one_uniform_positive_mass=float(m[2]),top16_mass=float(m[3]),
                    top1_mass=float(m[4]),effective_candidates=float(m[5]),designated_positive_mass=float(m[6]) if nm=='matched_oracle' else None)
    save('prior-metrics',output)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True);beta=fit();metrics(beta);print(beta,flush=True)
