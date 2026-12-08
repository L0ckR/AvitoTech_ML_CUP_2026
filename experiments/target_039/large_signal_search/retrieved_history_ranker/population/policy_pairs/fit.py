"""Test whether policy changes the population component on fixed real choices."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .source import CUT, OUT
from ..build import WIDTH, ORIGIN, atomic_json

HERE=Path(__file__).parent
FREQUENCY=slice(0,6); COVISITS=slice(6,10)


def average(x,w):
    return float(np.average(x,weights=w))


def aligned_sham(d):
    feed,first,rev,m=np.unique(d['feed'],return_index=True,return_inverse=True,return_counts=True)
    p=d['p'][first];n=d['n'][first];t=d['t'][first];rng=np.random.default_rng(349119)
    bins=(n-1)//16; clock=(t.astype('i8')-ORIGIN)//WIDTH
    keys=np.lexsort((rng.random(len(feed)),bins,clock,t>=CUT));offset=np.r_[0,np.flatnonzero((bins[keys][1:]!=bins[keys][:-1])|
            (clock[keys][1:]!=clock[keys][:-1])|((t[keys][1:]>=CUT)!=(t[keys][:-1]>=CUT)))+1,len(keys)]
    count=np.diff(offset);pos=np.arange(len(keys))-np.repeat(offset[:-1],count)
    partner=np.repeat(offset[:-1],count)+(pos+np.repeat((count+1)//2,count))%np.repeat(count,count)
    origin=np.arange(len(feed));origin[keys]=keys[partner]; ps=p[origin]
    np.testing.assert_array_equal(bins[origin],bins);np.testing.assert_array_equal(clock[origin],clock)
    np.testing.assert_array_equal(np.sort(p),np.sort(ps));np.testing.assert_array_equal(p[rev],d['p'])
    return ps[rev],1/m[rev],dict(distinct_feeds=len(feed),feeds_reallocated=int((origin!=np.arange(len(feed))).sum()),
        exact_p_values_changed=int(np.sum(p!=ps)),corr_real_placebo=float(np.corrcoef(p,ps)[0,1]),max_interval_seconds=WIDTH,seed=349119)


def direction(v,w):
    res=[]
    for col in range(v.shape[1]):
        a=v[:,col];ok=a!=0;res.append(dict(informative=int(ok.sum()),ties=int((~ok).sum()),
                   positive_higher_given_different=average(a[ok]>0,w[ok]) if ok.any() else None))
    return res


def main():
    d=dict(np.load(OUT/'source.npz'));p=d['p']; ps,w,shuffle=aligned_sham(d);fit=d['t']<CUT;hold=~fit
    cats={'all':np.ones(len(p),bool),'mostly_production':p<.05,'mixed':(p>=.05)&(p<.5),'mostly_random':p>=.5}
    denom=w[fit].sum(); p0=average(p[fit],w[fit]);prms=np.sqrt(average((p[fit]-p0)**2,w[fit])).clip(.05)
    g=(p-p0)/prms;gs=(ps-p0)/prms
    c=d['graph'][:,COVISITS];f=d['graph'][:,FREQUENCY];nu=d['nd'];nco=np.column_stack([nu,c]);expected=['history','shown','history_over_shown']
    shared=np.column_stack([nco,nco*g[:,None],f]);start_freq=shared.shape[1]-f.shape[1]
    wf=w[fit]/denom
    report=dict(cutoff=CUT,early_pairs=int(fit.sum()),late_pairs=int(hold.sum()),
        early_feeds=len(np.unique(d['feed'][fit])),late_feeds=len(np.unique(d['feed'][hold])),
        early_buyers=len(np.unique(d['uid'][fit])),late_buyers=len(np.unique(d['uid'][hold])),
        uid_intersection=len(np.intersect1d(d['uid'][fit],d['uid'][hold])),empirical_p_mean=p0,empirical_p_sd=float(prms),
        policy_shuffle=shuffle,frequency_direction=expected,descriptive={},models={})
    weights={}
    for period,pat in [('fit',fit),('late',hold)]:
        for name,m in cats.items():
            active=m&pat;report['descriptive'][f'{period}-{name}']=dict(pairs=int(active.sum()),feeds=len(np.unique(d['feed'][active])),
                        effective_p=average(p[active],w[active]),positive_higher=direction(f[active,:3],w[active]))
    for name,interaction in [('shared',None),('real',g),('sham',gs)]:
        x=shared if interaction is None else np.column_stack([shared,f*interaction[:,None]])
        scale=np.sqrt(np.average(x[fit].astype('f8')**2,weights=w[fit],axis=0)).clip(.05);x=x/scale
        xf=x[fit]; l2=.015
        def objective(v):
            score=xf@v
            return np.dot(wf,np.logaddexp(0.,-score))+.5*l2*np.dot(v,v), xf.T@(-wf*expit(-score))+l2*v
        opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-7,'maxiter':150})
        if not opt.success: raise RuntimeError(str(opt.message))
        pred=x@opt.x;w0=(opt.x/scale)[start_freq:start_freq+6]; wg=np.zeros(6) if interaction is None else (opt.x/scale)[-6:]
        target=w0+(1-p0)/prms*wg;prod=w0-p0/prms*wg;weights[name]=target;weights[name+'_production']=prod
        model=dict(regularization=l2,fit_objective=float(opt.fun),steps=opt.nit,weights_random=target.tolist(),weights_production=prod.tolist(),
                   full_coefficients=(opt.x/scale).tolist(),late={})
        for kind,v in cats.items():
            a=hold&v;wi=w[a];score=pred[a];model['late'][kind]=dict(pairs=int(a.sum()),feeds=len(np.unique(d['feed'][a])),
                conditional_log_loss=average(np.logaddexp(0.,-score),wi),prob_true_chosen=average(expit(score),wi),
                accuracy=average((score>0)+.5*(score==0),wi))
        report['models'][name]=model
    np.savez(OUT/'source-weights.npz',**weights);atomic_json(HERE/'source.json',report);print('source fits ready',flush=True)

if __name__=='__main__':main()
