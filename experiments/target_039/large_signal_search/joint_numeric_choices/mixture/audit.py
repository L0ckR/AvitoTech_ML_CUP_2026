"""Exhaustive subset checks independent of the production dynamic programming."""
from itertools import combinations
import numpy as np
from scipy.special import softmax
from . import run


def enumerate_m(s,m):
    n=len(s);bits=np.zeros((math_comb(n,m),n))
    for r,subset in enumerate(combinations(range(n),m)):bits[r,list(subset)]=1.
    prob=softmax(bits@s,axis=0);return bits,prob,bits.T@prob


def math_comb(n,k):
    import math
    return math.comb(n,k)


def exact(s,a,y,held):
    n,K=s.shape;m=int(y.sum());bits,pr,inc=enumerate_m(s,m)
    pi=softmax(a.ravel());q=inc@pi
    realized=(bits==y).all(1)
    pooled=pr@pi
    direct=-np.log(pooled[realized][0])/m
    composite=-np.log(q[y>0]/m).mean()
    if held is None:return direct,composite
    other=y.copy();other[held]=0;eligible=(bits[:,other>0]>0).all(1)
    cond=(bits[eligible].T@pooled[eligible])/pooled[eligible].sum()
    remaining=other==0
    return np.array([direct,composite,-np.log(cond[held]),-np.log(q[held]/q[remaining].sum()),
                     1+(cond[remaining]>cond[held]+1e-12).sum(),1+(q[remaining]>q[held]+1e-12).sum()])


def main():
    run.WORK.mkdir(exist_ok=True);run.native_cache=run.native();r=np.random.default_rng(92667)
    diff=[];ferr=[];grads=[];schecks=0
    for n in [3,5,8]:
        for m in range(1,n+1):
            K=4;s=r.normal(0,1,(n,K));a=r.normal(0,.5,(1,K));p=softmax(a,axis=1);y=np.zeros(n,'i1')
            y[r.choice(n,m,replace=False)]=1
            held=int(np.flatnonzero(y)[0]);w=dict(off=np.array([0,n],'i4'),y=y,pick=np.array([held],'i4'))
            truth=exact(s,a,y,held)
            for which in (0,1):
                vals,ds,dg=run.objective(s,p,w,which,True,True)
                diff.append(abs(truth[:4]-vals[0,:4]).max())
                # All nontrivial remaining alternatives have distinct random probabilities.
                if m<n:assert np.array_equal(truth[4:],vals[0,4:])
                for _ in range(2):
                    v=r.normal(size=s.shape);v/=np.linalg.norm(v);u=r.normal(size=a.shape);u/=np.linalg.norm(u)
                    eps=1.e-5
                    calc=(exact(s+eps*v,a+eps*u,y,None)[which]-exact(s-eps*v,a-eps*u,y,None)[which])/(2*eps)
                    grads.append(abs(calc-np.sum(ds*v)-np.sum(dg*u)))
            pc=r.random(n);pc/=pc.sum();weights=pc/np.cumsum(1/np.log2(np.arange(1,n+1)+1))
            w['grp']=np.array([0],'i4');w['counts']=np.array([np.r_[0.,weights]])
            got=run.forecast(s,p,w)
            want=sum(weights[z-1]*(enumerate_m(s,z)[2]@p.ravel()) for z in range(1,n+1))
            ferr.append(abs(got-want).max());schecks+=1
    assert max(diff)<1e-12 and max(ferr)<1e-12 and max(grads)<1e-8
    run.save('audit.json',dict(states=schecks,groups_tested=[3,5,8],every_realized_cardinality=True,
           compared_likelihood_masked_probability_and_logloss=float(max(diff)),max_inclusion_forecast_error=float(max(ferr)),
           max_gradient_error=float(max(grads)),rng=92667,comparisons=len(grads)))


if __name__=='__main__':main()
