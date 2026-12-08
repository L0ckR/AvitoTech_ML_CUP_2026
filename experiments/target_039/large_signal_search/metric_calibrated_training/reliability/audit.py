"""Enumerate exact fixed-size outcomes and test the temporal shrinkage independently."""
from itertools import combinations
import numpy as np
from scipy.special import logsumexp
from .fit import Conditional,ebayes,save

def main():
    rng=np.random.default_rng(84171)
    sizes=np.array([5,7,9,3,12]);k=[1,3,5,3,2]
    f=np.repeat(np.arange(len(sizes)),sizes)
    y=np.concatenate([np.r_[np.ones(z),np.zeros(n-z)] for n,z in zip(sizes,k)]).astype('u1')
    logits=rng.normal(size=len(f));x=np.ascontiguousarray(rng.normal(size=(len(f),3)),dtype='f4')
    c=Conditional(f,y);l,p,draws=c.run(logits,x,60000)
    err=[];samp=[];cov=[]
    for a,(start,n,count) in enumerate(zip(c.st,sizes,k)):
        idx=np.array(list(combinations(range(n),count)))
        qi=logits[start:start+n];scale=logsumexp(qi[idx].sum(1));mass=np.exp(qi[idx].sum(1)-scale)
        expected=np.bincount(idx.ravel(),weights=np.repeat(mass,count),minlength=n)
        err.append(abs(l[a]-scale+qi[:count].sum()));err.append(np.max(abs(p[start:start+n]-expected)))
        v=x[start:start+n][idx].astype('f8').sum(1);mean=mass@v;v-=mean
        refcov=(v*mass[:,None]).T@v
        samp.append(np.max(abs(draws[a].mean(0,dtype='f8')-mean)))
        cov.append(np.max(abs(np.cov(draws[a].T)-refcov)))
    assert max(err)<1e-10 and max(samp)<.045 and max(cov)<.1
    direction=rng.normal(size=len(f));step=1e-5
    l1=c.objective(logits+step*direction)[0];l0=c.objective(logits-step*direction)[0]
    exact=c.objective(logits)[1]@direction;finite=(l1-l0)/(2*step)
    assert abs(finite-exact)<1e-8
    blocks=np.repeat(np.arange(8),512)
    g=rng.normal(size=(len(blocks),48))
    g[:,:16]+=.14
    g[:,16:32]+=.14+np.repeat(np.tile([-.30,.30],4),512)[:,None]
    factors,z=ebayes(g,np.ones_like(g),blocks)
    means=[float(v.mean()) for v in np.split(factors,3)]
    assert means[0]>means[1]+.4 and means[0]>means[2]+.4
    save('audit',dict(exhaustive_slate_sizes=sizes.tolist(),cardinalities=k,max_loss_or_marginal_error=max(err),
         max_sampling_mean_error_60000=max(samp),max_sampling_cov_error_60000=max(cov),
         gradient_dot=exact,finite_difference=finite,synthetic_mean_retained_stable_alternating_null=means))
    print(means,exact,finite,max(err))
if __name__=='__main__':main()
