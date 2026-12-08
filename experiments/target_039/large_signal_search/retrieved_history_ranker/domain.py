"""Training-only evidence for random order; inference is always in the random-order domain."""
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
PARAMS=HERE/'domain-calibration.json'
CACHE=Path('/tmp/avito-retrieved-history-ranker/exploration')
LENGTH_CUTS=(80,120,200)
GAP_CUTS=(.03,.075,.15)


def basis(shard,rows,groups):
    x=shard.x[rows]
    r=shard.rank2[rows].astype('f4') / (2.*shard.size[groups,None])
    return np.column_stack((x, r, (x-.5)**2, (r-.5)**2,
                            np.maximum(r-.75,0), np.maximum(.25-r,0),
                            x==0., x==1., r[:,0]*r[:,2], r[:,3]*r[:,4],
                            (shard.idx[rows]<0))).astype('f4')


def score(shard,coef):
    off=shard.offset
    groups=np.repeat(np.arange(len(shard),dtype='i4'),shard.size)
    vals=np.empty(len(groups),'f4')
    weights=np.asarray(coef['weights'],'f4')
    biases=np.asarray(coef['categories'],'f4')
    for lo in range(0,len(groups),65536):
        sl=slice(lo,lo+65536)
        phi=basis(shard,sl,groups[sl])
        c=np.clip(shard.cat[sl].astype('i4')+1,0,len(biases)-1)
        # einsum avoids starting a full BLAS worker pool for a short matrix-vector product.
        vals[sl]=np.einsum('ij,j->i',phi,weights)+biases[c]
    return vals


def rank_center(x,group):
    order=np.lexsort((x,group))
    sx=x[order]; sg=group[order]
    start=np.r_[0,1+np.flatnonzero((sx[1:]!=sx[:-1])|(sg[1:]!=sg[:-1]))]
    count=np.diff(np.r_[start,len(x)])
    absolute=np.repeat(start+(count-1)*.5,count)
    begin=np.r_[0,1+np.flatnonzero(sg[1:]!=sg[:-1])]
    width=np.diff(np.r_[begin,len(x)])
    center=absolute-np.repeat(begin+(width-1)*.5,width)
    result=np.empty(len(x),'f8');result[order]=center
    ties=~np.r_[False,(sx[1:]!=sx[:-1])|(sg[1:]!=sg[:-1])]
    ties[0]=False
    return result,np.logical_or.reduceat(ties,begin)


def statistics(shard,coef,n_null=0):
    vals=score(shard,coef)
    n=shard.size.astype('i4')
    g=np.repeat(np.arange(len(n),dtype='i4'),n)
    off=shard.offset[:-1]
    a,_=rank_center(vals,g)
    b,dup=rank_center(-shard.pos.astype('i4'),g)
    den=np.sqrt(np.add.reduceat(a*a,off)*np.add.reduceat(b*b,off))
    factor=np.divide(np.sqrt(n-1.),den,out=np.zeros_like(den),where=den>0)
    z=np.add.reduceat(a*b,off)*factor
    maximum=np.maximum.reduceat(shard.pos,off).astype('f8')+1.
    gap=np.maximum(0.,maximum-n)/np.maximum(1.,maximum)
    valid=(n>=50)&~dup&(den>0)&(np.minimum.reduceat(shard.pos,off)>=0)
    rng=np.random.default_rng(809191+int(shard.part))
    randomised=[]
    for _ in range(n_null):
        # Assign the original unordered teacher scores to a fresh permutation of the same slots.
        p=np.lexsort((rng.random(len(a)),g))
        randomised.append(np.add.reduceat(a[p]*b,off)*factor)
    return z,gap,valid,np.column_stack(randomised) if randomised else None


def stratum(n,gap):
    return np.digitize(n,LENGTH_CUTS)*4+np.digitize(gap,GAP_CUTS)


def posterior(z,strata,mix):
    m=np.asarray(mix,'f8')[strata]
    pi,mu0,sd0,mu1,sd1=m.T
    log0=np.log(pi/sd0)-.5*((z-mu0)/sd0)**2
    log1=np.log((1-pi)/sd1)-.5*((z-mu1)/sd1)**2
    return np.exp(log0-np.logaddexp(log0,log1)).astype('f4')


@lru_cache(maxsize=1)
def calibration():
    b=PARAMS.read_bytes()
    return json.loads(b),hashlib.sha256(b).hexdigest()


def exploration(shard):
    """Per-feed [0,1] compatibility with a fitted permutation component, in shard order."""
    if shard.split in ('val','test'):
        return np.ones(len(shard),'f4')
    if shard.split!='train':
        raise ValueError(f'Unknown split {shard.split!r}')
    config,revision=calibration()
    signature=hashlib.sha256(revision.encode())
    # The cache follows the actual content, including position permutations in audit or replay.
    for key in ('feed','size','pos','cat','x','rank2'):
        a=np.asarray(getattr(shard,key))
        signature.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    signature.update(np.ascontiguousarray(shard.idx<0).view('u1'))
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/f'{int(shard.part):03}-{signature.hexdigest()[:20]}.npy'
    if path.exists():
        prob=np.load(path,allow_pickle=False)
        if prob.dtype==np.float32 and prob.shape==(len(shard),):return prob
    z,gap,valid,_=statistics(shard,config['proxy'])
    p=posterior(z,stratum(shard.size,gap),config['mixture'])
    p[~valid]=0.
    with tempfile.NamedTemporaryFile(dir=CACHE,suffix='.npy',delete=False) as tmp:
        np.save(tmp,p,allow_pickle=False)
        name=tmp.name
    os.replace(name,path)
    return p
