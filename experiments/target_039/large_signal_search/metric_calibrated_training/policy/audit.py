"""Exact enumeration of all PL permutations; independent analytic and finite gradients."""
from itertools import permutations

import numpy as np
from .method import getlib, policy, save


def enumerate_pl(s,y,tau):
    w=np.exp((s-s.max())/tau)
    d=1/np.log2(2.+np.arange(len(s)))
    idcg=d[:y.sum()].sum()
    reward,grad=0.,np.zeros(len(s))
    for order in permutations(range(len(s))):
        remaining=np.ones(len(s),bool); prob=1.; gradlog=np.zeros(len(s))
        for j in order[:-1]:
            total=w[remaining].sum(); prob*=w[j]/total
            gradlog[remaining]-=w[remaining]/total;gradlog[j]+=1;remaining[j]=False
        value=y[list(order)]@d/idcg if idcg else 1.
        reward+=value*prob;grad+=value*prob*gradlog/tau
    return reward,grad


def main():
    rng=np.random.default_rng(92);lib=getlib();records=[]
    for y,tau in [([1,0],.5),([0,1,0,1],.9),([1,1,0,0,1,0],.65),([1],1.),([0,0,0],.5),([1,1,1],.5)]:
        y=np.array(y,'i1');s=rng.normal(0,.7,len(y));s=s-s.mean()
        reward,grad=enumerate_pl(s,y,tau)
        eps=1e-5
        fd=np.array([(enumerate_pl(s+v*eps,y,tau)[0]-enumerate_pl(s-v*eps,y,tau)[0])/(2*eps) for v in np.eye(len(s))])
        np.testing.assert_allclose(grad,fd,atol=1e-9,rtol=0)
        ng=64;n=len(s)
        r,g=policy(lib,np.tile(s,ng),np.tile(y,ng),np.arange(ng+1)*n,np.arange(ng),tau,72181,4096)
        observed=np.column_stack([r,g.reshape(ng,n)]);actual=np.r_[reward,grad]
        se=observed.std(0,ddof=1)/np.sqrt(ng);err=np.abs(observed.mean(0)-actual)
        assert np.all(err<=5*se+1e-5)
        # The projection exactly eliminates the null score-shift direction for every draw.
        assert np.abs(g.reshape(ng,n).sum(1)).max()<1e-11
        records.append(dict(scores=s.tolist(),y=y.tolist(),tau=tau,permutations=int(np.math.factorial(n)) if hasattr(np,'math') else __import__('math').factorial(n),
            exact_reward=reward,mc_reward=float(r.mean()),exact_gradient=grad.tolist(),mc_gradient=g.reshape(ng,n).mean(0).tolist(),
            max_abs_error=float(err.max()),stderror=se.tolist(),numeric_gradient_err=float(np.abs(fd-grad).max())))
    save('audit.json',dict(checks=records,independent_groups=64,draws_each=4096,passed=True))
    print('audit passed',flush=True)


if __name__=='__main__':main()
