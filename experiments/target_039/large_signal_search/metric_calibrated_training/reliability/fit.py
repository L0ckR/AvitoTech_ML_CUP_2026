"""Learn a cardinality-conditional ranker and grade its directions by recipient reliability."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp
from ...cross_source_stack.library import gather
from ...cross_source_stack.proper import residuals
from ...cross_source_stack.stack import transform,make_baseline
from ...target_guided_updates.evaluate import components,assess,compare,official_scorer,FIT_END,TUNE_END

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-reliability')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice/val')
ALPHA=(0.,.125,.25,.5,1.)
G=8
R=96
RIDGE=.1

def arr(k):return np.load(TRAJ/(k+'.npy'),mmap_mode='r')

def save(k,v):
    (HERE/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

class Conditional:
    def __init__(self,f,y):
        st,n=components(f)
        self.off=np.r_[0,n.cumsum()].astype('i4')
        self.y=np.ascontiguousarray(y,dtype='u1')
        self.n=n;self.st=st
        self.k=np.add.reduceat(self.y.astype('i4'),st)
        assert np.all(self.k>0)
        disc=np.r_[0,(1/np.log2(np.arange(self.k.max())+2)).cumsum()]
        self.mass=1./disc[self.k]
        self.rowmass=np.repeat(self.mass,n)
        self.lib=ctypes.CDLL(str(WORK/'conditional.so')).conditional
        self.lib.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*2
        self.lib.restype=None
    def run(self,s,x=None,draws=0):
        s=np.ascontiguousarray(s,dtype='f8')
        if x is None:x=np.empty((0,0),'f4')
        assert x.flags['C_CONTIGUOUS'] and x.dtype==np.float32
        l=np.empty(len(self.n));inc=np.empty(len(s));samples=np.zeros((len(l),draws,x.shape[1]),'f4')
        def p(v):return ctypes.c_void_p(v.ctypes.data)
        self.lib(len(l),p(self.off),p(s),p(self.y),p(l),p(inc),draws,x.shape[1],p(x),p(samples))
        assert np.isfinite(l).all() and np.isfinite(inc).all()
        np.testing.assert_allclose(np.add.reduceat(inc,self.st),self.k,rtol=1e-10,atol=1e-10)
        return l,inc,samples
    def objective(self,s):
        l,p,_=self.run(s)
        return float(self.mass@l/len(l)),(p-self.y)*self.rowmass/len(l)

def design(signals,f,i,b,fit):
    cols,scale=transform(signals,f,b,fit)
    res=residuals(cols,f,b)
    st,n=components(f);ord0=np.lexsort((i,-b,f))
    rank=np.empty(len(i),'i4');rank[ord0]=np.arange(len(i))-np.repeat(st,n)+1
    display=(1./np.log2(1.+rank)).astype('f4')
    length=np.repeat(np.tanh(np.log2(n/80.)),n).astype('f4')
    x=np.column_stack((res,res*display[:,None],res*length[:,None]))
    x-=np.repeat(np.add.reduceat(x,st,axis=0)/n[:,None],n,axis=0)
    fs=fit[st];rms=np.sqrt((np.add.reduceat(x*x,st,axis=0)[fs]/n[fs,None]).mean(0))
    x/=np.maximum(rms,.05)
    return x,dict(source_scale=scale,feature_rms=rms.tolist(),features=list(signals))

def get_fit(old,cal,times):
    st=arr('ctx');feed=arr('feed_key');uid=arr('uid');time=arr('time')
    assert len(st)==len(old) and np.array_equal(time[st],times)
    oldfeeds=np.unique(st[old]);future=np.unique(st[cal|(times>FIT_END)])
    overlap=np.intersect1d(uid[oldfeeds][uid[oldfeeds]>0],uid[future][uid[future]>0])
    use=oldfeeds[(uid[oldfeeds]>0)&(~np.isin(uid[oldfeeds],overlap))]
    order=np.lexsort((feed[use],time[use],uid[use]))
    sorteduse=use[order];distinct=np.r_[True,np.diff(uid[sorteduse])!=0]
    chosen=np.sort(sorteduse[distinct]);mask=np.isin(st,chosen)
    assert np.array_equal(st[mask][np.r_[True,np.diff(st[mask])!=0]],chosen)
    assert len(np.unique(uid[chosen]))==len(chosen)
    # Cut only between timestamp ties. Every retained UID occurs exactly once.
    limits=np.quantile(time[chosen],np.arange(1,G)/G,method='inverted_cdf')
    seq=np.searchsorted(limits,time[chosen],side='left')
    rng=np.random.default_rng(1790315);perm=seq[rng.permutation(len(seq))]
    return mask,seq,perm,dict(old_feeds=len(oldfeeds),unknown_removed=int((uid[oldfeeds]==0).sum()),
        overlaps_with_other_known_official=len(overlap),distinct_fit_buyers=len(chosen),
        period_limits=limits.tolist(),block_sizes=np.bincount(seq).tolist(),
        chronological_min_max=[[int(time[chosen][seq==g].min()),int(time[chosen][seq==g].max())] for g in range(G)])

def fit_ridge(cond,x,base):
    z=minimize_scalar(lambda tau:cond.objective(tau*base)[0],bounds=(.1,4.),method='bounded',
                      options={'xatol':1e-8})
    tau=float(z.x);assert z.success
    def obj(w):
        loss,g=cond.objective(tau*base+x@w)
        return loss+.5*RIDGE*(w@w),x.T@g+RIDGE*w
    train=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=130,ftol=1e-13,gtol=1e-7))
    assert train.success,train.message
    return tau,train.x,dict(objective_before=obj(np.zeros(x.shape[1]))[0],objective_after=train.fun,
                            gradient_inf=float(np.max(np.abs(train.jac))),iterations=train.nit)

def directions(c,features,base,tau):
    _,inc,s=c.run(tau*base,features,R)
    mu=np.add.reduceat(features*inc[:,None],c.st,axis=0)
    observed=np.add.reduceat(features*c.y[:,None],c.st,axis=0)
    # Unbiased within-menu covariance for its own cardinality and feature range.
    s-=s.mean(axis=1,keepdims=True)
    k=features.shape[1]
    tmp=(s*np.sqrt(c.mass[:,None,None])).reshape(-1,k)
    cov=(tmp.T@tmp)/(len(c.n)*(R-1))
    del tmp
    eig,axes=np.linalg.eigh(cov)
    assert eig.min()>0
    proj=axes/np.sqrt(eig)[None,:]
    score=((observed-mu)*c.mass[:,None])@proj
    noise=np.empty_like(score)
    for a in range(0,len(score),128):
        ix=slice(a,a+128);u=s[ix].astype('f8')@proj
        noise[ix]=(u*u).sum(1)/(R-1)*c.mass[ix,None]**2
    return axes,score,noise,eig

def ebayes(score,noise,groups):
    sizes=np.bincount(groups)
    blockscore=np.stack([score[groups==g].mean(0) for g in range(G)])
    blockvar=np.stack([noise[groups==g].sum(0)/(sizes[g]**2) for g in range(G)])
    # Groups are equal-size apart from tied timestamps, retaining independence.
    mu=score.mean(0);v=blockvar.mean(0);observed=blockscore.var(0,ddof=1)
    sampling=noise.sum(0)/len(noise)**2
    drift=.5*np.maximum(0,observed-v)
    pred=sampling+(1+1/G)*drift
    df=len(mu);eps=1.e-16
    pred=np.maximum(pred,eps)
    # Spike and slab likelihood of normalized, correlated-noise-whitened directions.
    # Multiple starting points are solely to avoid a boundary or local solver solution.
    logs=np.log(pred)
    null=-.5*(logs+mu**2/pred)
    def terms(pi,t2):
        slab=-.5*(np.log(pred+t2)+mu**2/(pred+t2))
        return np.stack((np.log1p(-pi)+null,np.log(pi)+slab))
    def objective(w):
        return float(-logsumexp(terms(expit(w[0]),np.exp(w[1])),axis=0).sum())
    z0=max(np.mean(mu*mu),np.mean(pred),1.e-10)
    fits=[minimize(objective,[p,np.log(z0)],method='L-BFGS-B',bounds=((-12,12),(-28,5))) for p in (-3.,0.,3.)]
    best=min(fits,key=lambda z:z.fun);pi=float(expit(best.x[0]));tau2=float(np.exp(best.x[1]))
    logparts=terms(pi,tau2);post=np.exp(logparts[1]-logsumexp(logparts,axis=0))
    factor=post*tau2/(tau2+pred)
    if -float(null.sum())<=best.fun+1e-8:factor[:]=0.;pi=0.;tau2=0.
    return factor,dict(slab_probability=pi,slab_variance=tau2,mean=factor.mean(),n_less_than_tenth=int((factor<.1).sum()),
       n_over_half=int((factor>.5).sum()),min=float(factor.min()),max=float(factor.max()),factors=factor.tolist(),
       excess_noise_axes=int((observed>v).sum()),median_between_to_conditional_variance=float(np.median(observed/v)),
       noise=pred.tolist(),conditional_noise_of_mean=sampling.tolist(),excess_drift=drift.tolist(),
       temporal_block_gradients=blockscore.tolist(),population_score=mu.tolist())

def main():
    WORK.mkdir(exist_ok=True)
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-shared','-fPIC',
                    str(HERE/'conditional.cpp'),'-o',str(WORK/'conditional.so')],check=True)
    d,b,old,meta=make_baseline();f,i,y,t,cal=(d[k] for k in ('f','i','y','t','prior'))
    keys,signals,_,origins=gather('val')
    assert np.array_equal(keys['feed_id'],f) and np.array_equal(keys['item_id'],i)
    assert np.array_equal(f,arr('feed')) and np.array_equal(i,arr('item'))
    fit,period,shuffle,inventory=get_fit(old,cal,t)
    x,cfg=design(signals,f,i,b,fit)
    c=Conditional(f[fit],y[fit]);xx=np.ascontiguousarray(x[fit]);bb=b[fit].astype('f8')
    print('fit',len(c.n),xx.shape,flush=True)
    tau,w,stats=fit_ridge(c,xx.astype('f8'),bb)
    print('ridge',tau,stats,flush=True)
    axes,g,noise,eig=directions(c,xx,bb,tau)
    axisweight=axes.T@w
    beta={'ridge':w/tau};reliable={}
    for name,groups in [('time',period),('shuffled',shuffle)]:
        keep,reliable[name]=ebayes(g,noise,groups)
        beta[name]=(axes@(axisweight*keep))/tau
    delta={k:x@coef for k,coef in beta.items()}
    amp={k:np.sqrt(np.mean(np.add.reduceat(z[fit]**2,c.st)/c.n)) for k,z in delta.items()}
    scale=float(amp['time']/max(amp['ridge'],1.e-12))
    delta['ridge_rms']=delta['ridge']*scale
    def metric(m,z,alpha,official=None):
        return assess((b[m].astype('f8')+alpha*z[m]).astype('f4'),f[m],i[m],y[m],official)
    calgrid={k:[float(metric(cal,z,a)['ndcg'].mean()) for a in ALPHA] for k,z in delta.items()}
    best={k:ALPHA[int(np.argmax(v))] for k,v in calgrid.items()};common=best['time']
    save('frozen',dict(inventory=inventory,temperature=tau,fit=stats,config=cfg,origins=origins,information_eigenvalues=eig.tolist(),
       empirical_bayes=reliable,weights={k:v.tolist() for k,v in beta.items()},fit_rms=amp,ridge_matched_rms_factor=scale,
       prior_grid=calgrid,alpha=best,common_alpha=common,prior_sha256=meta['prior_sha256']))
    print('frozen',common,best,'rms',amp,flush=True)
    judge=official_scorer()
    out={}
    for wave,m in [('fit',fit),('prior',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy=y[m];ref=metric(m,delta['ridge'],0.,judge)
        def row(new,base):
            v=compare(new,base,yy);v['ndcg']=float(new['ndcg'].mean())
            pos=yy>0
            v['top10_enter']=int((pos&(new['rank']<=10)&(base['rank']>10)).sum())
            v['top10_exit']=int((pos&(new['rank']>10)&(base['rank']<=10)).sum())
            return v
        res={}
        commonstats={}
        for k,z in delta.items():
            commonstats[k]=metric(m,z,common,judge)
            res[k]=dict(common=row(commonstats[k],ref),own=row(metric(m,z,best[k]),ref),unit=row(metric(m,z,1.),ref))
        out[wave]=dict(feeds=len(ref['ndcg']),base=float(ref['ndcg'].mean()),arms=res,
            common_time_compared={k:row(commonstats['time'],s) for k,s in commonstats.items() if k!='time'})
        print(wave,{k:round(v['common']['delta'],7) for k,v in res.items()},flush=True)
    save('results',dict(waves=out))
if __name__=='__main__':main()
