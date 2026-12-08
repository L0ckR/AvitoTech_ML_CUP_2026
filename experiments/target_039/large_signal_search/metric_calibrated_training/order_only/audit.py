"""Check all order-only objectives against independent enumeration and raw pair losses."""
from itertools import permutations

import numpy as np

from .common import TAU,objective,save,setup


def main():
    b=np.array([1.1,.2,.2,1.6,-.55,.11]);n=len(b)
    y=np.array([1,0,1,0,1,0],'i1');keys=np.arange(n,dtype='i4')
    d=dict(i=keys,f=np.zeros_like(keys),b=b,y=y,off=np.array([0,n],'i4'))
    z=setup(d,np.array([0]));floor=setup(d,np.array([0]),.16)
    h=z['h'];slots=z['grid'];disc=1./np.log2(2.+keys);idcg=disc[:y.sum()].sum()
    expected=np.zeros(n);w=np.exp((slots-slots.max())/TAU)
    for permutation in permutations(keys):
        p=np.array(permutation);weights=w[p];den=np.cumsum(weights[::-1])[::-1]
        expected[p]+=np.prod(weights/den)*disc
    err=float(np.max(np.abs(expected-h)))
    assert err<2e-8,(err,h,expected)
    rng=np.random.default_rng(187)
    maxerr=np.zeros(3);mono=np.zeros(2);swaps=[]
    for _ in range(24):
        current=b+rng.uniform(-.5,.5,n);order=np.lexsort((keys,y,-current));labels=y[order]
        vals={}
        for k in range(3):
            got=objective(z,current,np.zeros(n,'f4'),[0.],k)[0,0]
            if k==0:oracle=labels@expected/idcg
            else:
                logit=slots if k==1 else current[order]
                oracle=-np.logaddexp(0.,logit[labels==0,None]-logit[labels>0]).mean()
            maxerr[k]=max(maxerr[k],abs(got-oracle));vals[k]=got
            if k<2:
                for trans in [lambda v:4.7*v+3.2,lambda v:np.exp(v),lambda v:v**3+v]:
                    val=objective(z,trans(current),np.zeros(n,'f4'),[0.],k)[0,0]
                    mono[k]=max(mono[k],abs(val-got))
        for j in range(n-1):
            now=current.copy();a,c=order[j:j+2];now[a],now[c]=now[c],now[a]
            exact=(labels[j+1]-labels[j])*(expected[j]-expected[j+1])/idcg
            received=objective(z,now,np.zeros(n,'f4'),[0.],0)[0,0]-vals[0]
            swaps.append(abs(received-exact))
    assert np.max(maxerr)<2e-8 and np.max(mono)==0. and max(swaps)<2e-8
    save('audit.json',dict(complete_orders=720,examples=24,adjacent_swaps=len(swaps),
        archived_utility_max_error=err,half_step_quadrature=float(np.abs(h-floor['h']).max()),
        exact_objective_max_errors=maxerr.tolist(),strictly_monotone_transform_max_errors=mono.tolist(),swap_max_error=max(swaps)))


if __name__=='__main__':main()
