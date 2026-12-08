"""Apply the source credit correction only for dyads resembling two actual actions."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from ..fit import VAL_REPS, GRID, load_source
from ..source import WORK
from .....sequential_transducer.context_readout.fit import make_baseline
from .....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer

HERE=Path(__file__).resolve().parent
ARMS=('true','sham','mean')


def degree(p):
    return np.clip((p-.5)/.35,0,1)


def learn(src):
    x=src['rep']
    fit=src['split']==1
    mu=x[fit].mean((0,1),dtype='f8')
    sd=np.maximum(x[fit].std((0,1),dtype='f8'),.025)
    def norm(h):
        return np.clip((h-mu)/sd,-5,5)
    za,zb,zc=norm(x[fit]).transpose(1,0,2)
    def features(a,b):
        return np.concatenate((.5*(a+b),np.abs(a-b),a*b),axis=-1)
    v=np.r_[features(za,zb),features(za,zc)]
    controls=np.random.default_rng(1431).integers(0,2,size=len(za))
    models={}
    for name in ARMS:
        z=v[:,:len(mu)] if name=='mean' else v
        t=np.r_[controls,1-controls] if name=='sham' else np.r_[np.ones(len(za)),np.zeros(len(za))]
        def cost(w):
            h=z@w[:-1]+w[-1]
            dy=(expit(h)-t)/len(t)
            return np.mean(np.logaddexp(0,h)-t*h)+.05*(w[:-1]@w[:-1]), np.r_[z.T@dy+.1*w[:-1],dy.sum()]
        res=minimize(cost,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=200,gtol=1e-8,ftol=1e-12))
        assert res.success
        weights=np.zeros(3*len(mu)+1,'f4')
        weights[:len(res.x)-1]=res.x[:-1]
        weights[-1]=res.x[-1]
        models[name]=weights
    return models,mu.astype('f4'),sd.astype('f4')


def gates(a,b,ww):
    # Coordinates are standardized. The comparator is invariant to interchanging a and b.
    t1,t2,t3=np.split(ww[:-1],3,axis=0)
    return expit((a+b)@(.5*t1)+np.abs(a-b)@t2+(a*b)@t3+ww[-1])


def main():
    src=load_source()
    weights,mu,sd=learn(src)
    ww=np.stack(list(weights.values()),axis=-1)
    cache=np.load(WORK/'transfer.npz')
    raw_w=cache['weights'][:,list(cache['names']).index('real')]
    mask=src['split']==2
    s=src['rep'][mask]
    zz=np.clip((s-mu)/sd,-5,5)
    delta=s.astype('f8')@raw_w
    orig=src['logits'][mask]
    g=[gates(zz[:,0],zz[:,j],ww) for j in (1,2)]
    result={'source':{},'calibration':{},'waves':{}}
    for k,arm in enumerate(ARMS):
        u,v=g[0][:,k],g[1][:,k]
        result['source'][arm]=dict(pairs=len(u),matched_triplet_auc=float(((u>v)+.5*(u==v)).mean()),
            threshold_rates=[float((u>.5).mean()),float((v>.5).mean())])
        for j,p in [(1,u),(2,v)]:
            prior=orig[:,0]-orig[:,j]
            h=prior+degree(p)*(delta[:,0]-delta[:,j])
            result['source'][arm][str(j)]=dict(corrected=int(((prior<0)&(h>0)).sum()),
                spoiled=int(((prior>0)&(h<0)).sum()),accuracy=float(((h>0)+.5*(h==0)).mean()))
    d,b,fit,_=make_baseline()
    f,i,y,t,cal=[d[k] for k in ('f','i','y','t','prior')]
    st,n=components(f)
    key=pl.read_parquet(VAL_REPS/'seed42-keys.parquet')
    ix=np.lexsort((key['item_id'].to_numpy(),key['feed_id'].to_numpy()))
    np.testing.assert_array_equal(key['item_id'].to_numpy()[ix],i)
    np.testing.assert_array_equal(key['feed_id'].to_numpy()[ix],f)
    hs=np.load(VAL_REPS/'seed42-hidden.npy',mmap_mode='r')
    corrections=np.empty((len(f),len(ARMS)+1),'f8')
    for start in range(0,len(n),64):
        end=min(len(n),start+64)
        sizes=n[start:end];lo=st[start];lim=st[end] if end<len(n) else len(f)
        local=np.r_[0,np.cumsum(sizes)]
        X=hs[ix[lo:lim]]
        z=np.clip((X-mu)/sd,-5,5)
        shift=X.astype('f8')@raw_w
        batch=b[lo:lim]
        anchors=np.zeros((len(sizes),6),'i4')
        mass=np.zeros((len(sizes),6),'f8')
        for doc,(a,c) in enumerate(zip(local[:-1],local[1:])):
            top=np.lexsort((i[lo+a:lo+c],-batch[a:c]))[:6]+a
            q=np.exp(batch[top].astype('f8')-batch[top].max())
            anchors[doc,:len(top)]=top
            mass[doc,:len(top)]=q/q.sum()
        signal=np.zeros((len(z),len(ARMS)+1))
        for j in range(6):
            other=np.repeat(anchors[:,j],sizes)
            w=np.repeat(mass[:,j],sizes)*(shift-shift[other])
            p=gates(z,z[other],ww)
            signal[:,:len(ARMS)]+=w[:,None]*degree(p)
            signal[:,-1]+=w
        # Uniformly applying the correction differs from the native signal by a per-feed constant.
        neutral=shift-signal[:,-1]
        assert np.max(np.abs(neutral-np.repeat(neutral[local[:-1]],sizes))) < 1e-10
        corrections[lo:lim]=signal
    names=(*ARMS,'always')
    cc=corrections-np.repeat(np.add.reduceat(corrections,st,axis=0)/n[:,None],n,axis=0)
    off=b.astype('f8')-np.repeat(np.add.reduceat(b.astype('f8'),st)/n,n)
    w=1/np.repeat(n,n)[fit];w/=w.sum()
    slope=(w*off[fit])@cc[fit]/(w@(off[fit]**2))
    cc=(cc-off[:,None]*slope)*float(cache['scale'])
    np.testing.assert_allclose(cc[:,-1],cache['full_val_delta'][:,0],atol=4e-6,rtol=1e-6)
    base=assess(b[cal],f[cal],i[cal],y[cal])
    chosen=[]
    for k,name in enumerate(names):
        curve=[float((assess((b[cal]+v*cc[cal,k]).astype('f4'),f[cal],i[cal],y[cal])['ndcg']-base['ndcg']).mean()) for v in GRID]
        chosen.append(GRID[int(np.argmax(curve))])
        result['calibration'][name]=dict(curve=curve,weight=chosen[-1],slope=float(slope[k]))
    judge=official_scorer()
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]
        base=assess(b[mask],ff,ii,yy,judge)
        entry={}
        same=[]
        for k,arm in enumerate(names):
            def predict(v):
                return assess((b[mask]+v*cc[mask,k]).astype('f4'),ff,ii,yy,judge)
            same.append(predict(chosen[0]))
            entry[arm]=dict(own=compare(predict(chosen[k]),base,yy),equal=compare(same[-1],base,yy),
                            fixed=compare(predict(1/16),base,yy))
        entry['paired']={arm:compare(same[0],same[k],yy) for k,arm in enumerate(names) if k}
        result['waves'][name]=entry
    np.savez(WORK/'mixed-opponents.npz',mu=mu,sd=sd,gate=ww,slope=slope,weights=np.array(chosen))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v['true']['own']['delta'] for k,v in result['waves'].items()})

if __name__=='__main__':
    main()
