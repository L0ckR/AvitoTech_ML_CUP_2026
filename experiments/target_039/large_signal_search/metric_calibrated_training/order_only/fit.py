"""Directly optimize fixed-grid assignment by scoring complete observed crossings."""
import json
import time
from pathlib import Path

import numpy as np

from .common import HERE, MODES, SEEDS, SIGMA, SOURCE, STEPS, WORK, library, objective, pointers, save, setup

ROUNDS=5


def blocks(d):
    path=WORK/'fit-stage.npz'
    if path.exists():
        with np.load(path) as arch:return {k:arch[k] for k in arch.files}
    fit=np.flatnonzero(d['fit']);z=setup(d,fit)
    np.savez(path,**z)
    return z


def dictionary(x,z,seed):
    off=z['off'];size=np.diff(off);g=len(size)
    xcenter=x-np.repeat(np.add.reduceat(x.astype('f8'),off[:-1],axis=0)/size[:,None],size,axis=0).astype('f4')
    mass=np.repeat((1/(g*size)).astype('f4'),size)
    cov=(xcenter.T@(mass[:,None]*xcenter)).astype('f8')
    stabilized=cov+.15*np.diag(np.maximum(np.diag(cov),.01))
    signal=[np.zeros(len(x),'f8') for _ in range(3)]
    library().proposals(g,*pointers(off,z['y'],z['b'],z['rank'],z['h'],z['idcg']),.2*SIGMA,*pointers(*signal))
    rng=np.random.default_rng(seed+150917);coeff=[];names=[]
    for j in range(9):
        keep=np.ones(g,bool) if j==0 else rng.random(g)<.5
        weights=np.repeat(keep,size)
        rhs=x.T@(np.column_stack(signal)*weights[:,None]);directions=np.linalg.solve(stabilized,rhs)
        coeff.extend(directions.T);names.extend([f'{s}_{j}' for s in ('raw','near','swap')])
    random=rng.standard_normal((x.shape[1],10))
    coeff.extend(np.linalg.solve(stabilized,random).T);names.extend([f'rand_{j}' for j in range(10)])
    coeff.extend(np.eye(x.shape[1])[128:]);names.extend([f'field_{j}' for j in range(128,x.shape[1])])
    basis=np.array(coeff)
    scale=np.sqrt(np.einsum('ij,jk,ik->i',basis,cov,basis))
    assert np.min(scale)>1e-6
    return np.ascontiguousarray((basis*SIGMA/scale[:,None]).astype('f4')),names


def train(z,x,basis,names,seed,mode):
    b=z['b'];t=time.monotonic();label=MODES[mode]
    pred=b.copy();weight=np.zeros(basis.shape[1],'f8');rounds=[]
    candidates=np.ascontiguousarray(basis@x.T,'f4')
    for r in range(ROUNDS):
        outcomes=[]
        for direction in candidates:
            risk=objective(z,pred,direction,STEPS,mode)
            outcomes.append(risk.mean(0))
        out=np.array(outcomes)
        k,a=np.unravel_index(np.argmax(out),out.shape);h=STEPS[a]
        assert np.ptp(out[:,0])==0.
        pred+=h*candidates[k];weight+=h*basis[k]
        rounds.append(dict(round=r+1,direction=names[k],step=h,before=float(out[0,0]),after=float(out[k,a]),
                           tested=int(out.size),positive_pairs_exactly_evaluated=int((np.diff(z['pptr'])*(np.diff(z['off'])-np.diff(z['pptr']))).sum())))
        print(label,seed,r+1,rounds[-1],flush=True)
    np.testing.assert_allclose(x@weight,pred-b,rtol=0,atol=2e-5)
    return weight,dict(rounds=rounds,seconds=time.monotonic()-t)


def main():
    with np.load(SOURCE/'data.npz') as source:d={k:source[k] for k in source.files}
    z=blocks(d);features=np.load(SOURCE/'features.npy',mmap_mode='r');x=features[z['rows']]
    runs={}
    for seed in SEEDS:
        basis,names=dictionary(x,z,seed)
        for mode,label in enumerate(MODES):
            weight,log=train(z,x,basis,names,seed,mode)
            delta=np.empty(len(features),'f4')
            for j in range(0,len(features),49152):
                sl=slice(j,j+49152);delta[sl]=features[sl].astype('f8')@weight
            st=d['off'][:-1];n=np.diff(d['off']);delta=(delta.astype('f8')-np.repeat(np.add.reduceat(delta.astype('f8'),st)/n,n)).astype('f4')
            np.save(WORK/f'{label}-{seed}.npy',delta)
            np.save(WORK/f'coef-{label}-{seed}.npy',weight)
            runs[f'{label}-{seed}']=log
            save('training.json',dict(arms=runs,dictionary=len(names),steps=STEPS.tolist(),rms=SIGMA,fit=len(z['off'])-1,
                positive_rows=len(z['positive']),candidate_rows=len(x),expansion_error=float(z['special_error'])))


if __name__=='__main__':main()
