"""Use inferred slate boundaries only in each buyer's history before the ranking request."""
import json

import numpy as np
from scipy.special import expit,logit

from ....catalog_comparisons.missing_history_context.direct.evaluate import fit_readout, GRID
from ....sequential_transducer.context_readout.fit import make_baseline
from ....sequential_transducer.data import Shard, parts, vectors
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from .model import HERE, WORK, ARMS, units, features, code_key

LENGTH=32
HAZARD=1/6


def extract_hazards(feed,bank,model):
    result=np.zeros((len(feed),LENGTH-1,len(ARMS)),'f4')
    valid=np.zeros((len(feed),LENGTH-1),bool)
    seen=np.zeros(len(feed),bool)
    for num in parts('val'):
        sh=Shard('val',num)
        loc=np.searchsorted(feed,sh.feed)
        np.testing.assert_array_equal(feed[loc],sh.feed)
        assert not seen[loc].any()
        seen[loc]=True
        for r in range(len(loc)):
            length=min(int(sh.hlen[r]),LENGTH)
            if length<2: continue
            j=np.arange(length-1); ctx=j[:,None]+np.arange(2,10)[None,:]
            past=units(bank,sh.hidx[r,:LENGTH+8])
            c,t,s=sh.hcat[r],sh.htype[r],sh.hsource[r]
            def event(k):
                return past[k],c[k],t[k],s[k]
            hv=past[ctx].copy()
            hv[ctx>=sh.hlen[r]]=0
            x=features(event(j+1),event(j),(hv,c[ctx]))
            result[loc[r],j]=((x-model['mu'])/model['sd'])@model['weights']
            valid[loc[r],j]=np.isin(code_key(t[j+1],s[j+1],t[j],s[j]),model['supported_codes'])
    assert seen.all()
    return result,valid


def calibrate(logits,valid,train):
    ok=valid[train]
    count=ok.sum(1)
    assert ok.any()
    sample=logits[train][ok]
    w=np.repeat(1/np.maximum(count,1),count)
    w/=w.sum()
    offsets=[]
    for v in sample.T:
        a,b=-40.,40.
        for _ in range(45):
            mid=(a+b)*.5
            if w@expit(v+mid)>HAZARD: b=mid
            else: a=mid
        offsets.append(.5*(a+b))
    probs=np.where(valid[:,:,None],expit(logits+np.array(offsets)),HAZARD)
    return probs,offsets


def summarize(sim,same,available,weights):
    w=weights[:,None]*available
    uniform=np.maximum(w.sum(0),1e-8)
    avg=np.einsum('hc,hc->c',sim,w)/uniform
    best=np.maximum(0,sim)*w
    cat=same*weights[:,None]
    cat_weight=cat.sum(0)/weights.sum()
    mass=w*same
    cat_avg=(sim*mass).sum(0)/np.maximum(mass.sum(0),1e-8)
    return np.column_stack((avg,best.max(0),cat_weight,cat_avg))


def candidate_scores(feed,st,n,item,bank,hazards):
    v=np.zeros((len(item),len(ARMS)+1,4),'f4')
    for num in parts('val'):
        sh=Shard('val',num)
        loc=np.searchsorted(feed,sh.feed)
        for r,m in enumerate(loc):
            length=min(int(sh.hlen[r]),LENGTH)
            lo,hi=sh.offset[r:r+2]
            ordered=lo+np.argsort(sh.iid[lo:hi])
            out=slice(st[m],st[m]+n[m])
            np.testing.assert_array_equal(sh.iid[ordered],item[out])
            if not length: continue
            hidx=sh.hidx[r,:length]
            iv=units(bank,sh.idx[ordered])
            hv=units(bank,hidx)
            sim=hv@iv.T
            same=sh.hcat[r,:length,None]==sh.cat[ordered][None,:]
            available=(hidx>=0)[:,None]&(sh.idx[ordered]>=0)[None,:]
            ordinary=(1-HAZARD)**np.arange(length)
            v[out,0]=summarize(sim,same,available,ordinary)
            for k in range(len(ARMS)):
                weight=np.r_[1.,np.cumprod(1-hazards[m,:length-1,k])]
                v[out,k+1]=summarize(sim,same,available,weight)-v[out,0]
    assert np.isfinite(v).all()
    return v


def main():
    d,base,fit,_=make_baseline()
    f,i,t,y,cal=[d[k] for k in ('f','i','t','y','prior')]
    st,n=components(f)
    model=dict(np.load(WORK/'model.npz'))
    bank=vectors('val')
    z,valid=extract_hazards(f[st],bank,model)
    pp,offsets=calibrate(z,valid,fit[st])
    v=candidate_scores(f[st],st,n,i,bank,pp)
    result=dict(logit_offsets=offsets,supported_codes=len(model['supported_codes']),
                official_feeds_with_supported_edges=int(valid.any(axis=1).sum()),
                source_comparator_terms=len(model['mu']),calibration={},waves={})
    def readout(tag,x,b):
        delta,parameters=fit_readout(x,b,y,f,fit)
        curve=[float(assess((b[cal]+a*delta[cal]).astype('f4'),f[cal],i[cal],y[cal])['ndcg'].mean()) for a in GRID]
        chosen=GRID[np.argmax(curve)]
        result['calibration'][tag]=dict(weight=chosen,curve=curve,parameters=parameters)
        return delta,chosen
    b=base.astype('f8')
    normal,w=readout('constant',v[:,0],b)
    constant=b+w*normal
    score=dict(parent=b,constant=constant)
    deltas={}
    for k,name in enumerate(ARMS):
        deltas[name],a=readout(name,v[:,k+1],constant)
        score[name]=constant+a*deltas[name]
    for name in ARMS:
        score[name+'_equal']=constant+result['calibration']['true']['weight']*deltas[name]
        score[name+'_fixed']=constant+.25*deltas[name]
    judge=official_scorer()
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]
        ev={k:assess(s[mask].astype('f4'),ff,ii,yy,judge) for k,s in score.items()}
        result['waves'][name]=dict(feeds=len(ev['parent']['ndcg']),
            vs_parent={k:compare(val,ev['parent'],yy) for k,val in ev.items() if k!='parent'},
            true_vs_control={k:compare(ev['true'],ev[k],yy) for k in ('constant','sham','codes','sham_equal','codes_equal')})
    (HERE/'official.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v['vs_parent']['true']['delta'] for k,v in result['waves'].items()})

if __name__=='__main__':
    main()
