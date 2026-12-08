"""Protected linear probe of the population features above the released ranking."""
import json
import numpy as np
from scipy.optimize import minimize

from .build import HERE, arr, atomic_json
from .features import cache_path
from .. import evaluate as parent_eval
from ...sequential_transducer.data import parts
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import assess

DOSES=(0.,1/16,1/8,1/4,1/2,1.)


def inputs():
    f=[]; i=[]; cat=[]; x=[]
    for part in parts('val'):
        f.append(np.repeat(arr('val',part,'feed'),arr('val',part,'size')));i.append(arr('val',part,'iid'))
        cat.append(arr('val',part,'cat'));x.append(np.load(cache_path('val',part),mmap_mode='r'))
    f=np.concatenate(f);i=np.concatenate(i);cat=np.concatenate(cat);x=np.concatenate(x);order=np.lexsort((i,f))
    d=dict(np.load(parent_eval.DATA));o=d['off'];cx,f,i=cat[order],f[order],i[order]
    np.testing.assert_array_equal(f,d['f']);np.testing.assert_array_equal(i,d['i']);x=x[order].astype('f4')
    old,base,fit,_=make_baseline();np.testing.assert_array_equal(old['f'],f);np.testing.assert_array_equal(old['i'],i)
    receipt=json.loads((parent_eval.kernel.HERE/'submission.json').read_text());current=parent_eval.parent_validation(d,receipt)
    assert fit[o[:-1]].sum()==5006 and not np.any(fit & np.repeat(d['cal']|d['early']|d['late'],np.diff(o)))
    return d,base,fit,current,x,cx


def placebo(x,cat,base,d):
    # Preserve graph counts per slate and per category/history-popularity quartile.
    # Circular half-turn in base-score order within each block, with true ties broken by item ID.
    group=np.minimum((np.float32(4)*x[:,3]).astype('i4'),3)
    order=np.lexsort((d['i'],base,group,cat,d['f']))
    new=order.copy(); cuts=np.r_[0,np.flatnonzero((d['f'][order][1:]!=d['f'][order][:-1]) |
        (cat[order][1:]!=cat[order][:-1]) | (group[order][1:]!=group[order][:-1]))+1,len(order)]
    length=np.diff(cuts);rel=np.arange(len(order))-np.repeat(cuts[:-1],length)
    src=np.repeat(cuts[:-1],length)+(rel+np.repeat((length+1)//2,length))%np.repeat(length,length)
    new[order]=order[src]; altered=x.copy();altered[:,6:]=x[new,6:]
    return altered,dict(rows_moved=int((new!=np.arange(len(new))).sum()),binary_changed=int(np.count_nonzero(x[:,9]!=altered[:,9])))


def fit_panel(x,b,y,fit,off):
    n=np.diff(off); sel=fit[off[:-1]];sz=n[sel];start=np.r_[0,sz.cumsum()[:-1]]
    # Equal feed mass in centering and scaling. beta expresses the base-score temperature.
    center=np.add.reduceat(x,off[:-1],axis=0)/n[:,None]; xc=x-np.repeat(center,n,axis=0)
    sd=np.sqrt(np.mean(np.add.reduceat(xc[fit]**2,start,axis=0)/sz[:,None],axis=0)).clip(.05)
    z=(xc/sd).astype('f4');bv=parent_eval.standardized(b,off)[fit];z_fit=np.column_stack([bv,z[fit]]).astype('f8')
    yy=y[fit].astype('f8');kk=np.add.reduceat(yy,start);target=yy/np.repeat(kk,sz)
    penalty=np.r_[.001,np.full(z.shape[1],.03)]
    def value(w):
        s=z_fit@w; sm=np.repeat(np.maximum.reduceat(s,start),sz);p0=np.exp(s-sm);norm=np.add.reduceat(p0,start)
        cost=(np.log(norm).sum()-np.dot(target,s-sm))/len(sz)+.5*np.dot(penalty,w*w)
        g=z_fit.T@(p0/np.repeat(norm,sz)-target)/len(sz)+penalty*w
        return cost,g
    result=minimize(value,np.r_[1.,np.zeros(z.shape[1])],jac=True,method='L-BFGS-B',options={'gtol':1e-7,'maxiter':100})
    if not result.success or result.x[0]<=0: raise RuntimeError(str(result.message))
    signal=z@result.x[1:]/result.x[0]
    return signal,dict(coef=result.x.tolist(),scale=sd.tolist(),iterations=result.nit,loss=float(result.fun))


def main():
    d,b,fit,current,x,c=inputs();off=d['off'];sh,shamstats=placebo(x,c,b,d)
    incumbent=parent_eval.standardized(current,off); report={'grid':DOSES,'parent_public':parent_eval.PUBLIC,'placebo':shamstats,'arms':{}}
    n=np.diff(off); masks={k:np.repeat(d[k],n) for k in ('cal','early','late')}
    def metric(s,take): return assess(s[take],d['f'][take],d['i'][take],d['y'][take])['ndcg']
    baseline={k:metric(current,m) for k,m in masks.items()}
    for name,fields in [('frequency',x[:,:6]),('real',x),('permuted',sh)]:
        signal,model=fit_panel(fields,b,d['y'],fit,off)
        def prediction(a): return current if a==0 else (incumbent+a*signal).astype('f4')
        curve=[float((metric(prediction(a),masks['cal'])-baseline['cal']).mean()) for a in DOSES]
        dose=DOSES[int(np.argmax(curve))];raw=prediction(dose);waves={}
        for period,m in masks.items():
            gains=metric(raw,m)-baseline[period]
            waves[period]=dict(feeds=len(gains),base=float(baseline[period].mean()),delta=float(gains.mean()),
                               helped=int((gains>1e-12).sum()),hurt=int((gains< -1e-12).sum()),
                               fixed_one_eighth=float((metric(prediction(1/8),m)-baseline[period]).mean()))
        report['arms'][name]=dict(fit=model,cal_curve=curve,dose=dose,waves=waves)
    atomic_json(HERE/'readout.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
