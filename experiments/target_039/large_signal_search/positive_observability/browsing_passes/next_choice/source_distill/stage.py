"""Student inputs are calculated on the original, unmodified source menu, before filtering risk-set rows."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from ..data import WORK as PARENT,NA,NO,Shard,parts,vectors,CUT
from .....input_information.sequence_negatives.choice_pilot.data import get_features,NF,ARCHIVE,WORK as OFFICIAL
from .....input_information.sequence_negatives.assess import pre_cut_buyers
from ..fit import distribution

HERE=Path(__file__).parent
WORK=PARENT/'source-distill'
SEED=27531
T=2.


def save(name,value):
    (HERE/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


def worker(ps):
    roster=np.load(PARENT/'roster.npy');off=np.load(PARENT/'offset.npy')
    x=np.load(WORK/'X.npy',mmap_mode='r+');cat=np.load(WORK/'cat.npy',mmap_mode='r+')
    bank=vectors('train');count=0
    for part in ps:
        sh=Shard('train',int(part))
        for j in np.flatnonzero(roster[:,0]==part):
            _,g,feed,uid,a,b,_,split,n,_,gap,_=roster[j]
            slots=np.arange(n+1)
            # Compute list-relative features with ALL candidates present. The model sees independent rows thereafter.
            X,_,c=get_features(sh,g,slots,bank)
            keep=slots!=a;sl=slice(off[j],off[j+1])
            assert sh.feed[g]==feed and sh.uid[g]==uid and len(X)==n+1
            assert sh.target[sh.offset[g]+b]==1
            x[sl]=X[keep];cat[sl]=c[keep]
            count+=n
    x.flush();cat.flush();return count


def main():
    WORK.mkdir(exist_ok=True)
    roster=np.load(PARENT/'roster.npy');off=np.load(PARENT/'offset.npy');n=int(off[-1])
    sizes=np.diff(off)
    assert np.array_equal(sizes,roster[:,8]) and len(np.unique(roster[:,3]))==len(roster)
    assert not len(np.intersect1d(roster[roster[:,7]==2,3],pre_cut_buyers()))
    known=np.concatenate([Shard(z,p).uid for z in ('val','test') for p in parts(z)])
    assert not len(np.intersect1d(roster[:,3],known[known>0]))
    for name,shape,dt in [('X',(n,NF),'f4'),('cat',(n,),'i2')]:
        arr=np.lib.format.open_memmap(WORK/(name+'.npy'),mode='w+',shape=shape,dtype=dt);arr.flush();del arr
    p=np.unique(roster[:,0])
    with ProcessPoolExecutor(max_workers=3) as pool:
        done=list(pool.map(worker,[p[j::3] for j in range(3)]))
    assert sum(done)==n
    teacher=np.load(PARENT/'model.npz')
    coef=teacher['real_coef'];cnt=teacher['real_center'];std=teacher['real_scale'];nr=NA+NO
    common=np.load(PARENT/'common.npy',mmap_mode='r')[:,:NA]
    base=np.clip((common-cnt[:NA])/std[:NA],-6,6)@coef[:NA]
    grp=np.repeat(np.arange(len(sizes),dtype='i4'),sizes)
    diag={}
    for arm in ('real','sham'):
        relation=np.load(PARENT/(arm+'.npy'),mmap_mode='r')
        rel=np.clip((relation-cnt[nr:])/std[nr:],-6,6)@coef[nr:]
        score=base+rel;p,_=distribution(score/T,off,grp)
        assert np.isfinite(score).all() and np.allclose(np.add.reduceat(p,off[:-1]),1,atol=1e-5)
        np.save(WORK/('target-'+arm+'.npy'),p)
        diag[arm]={'mean_entropy':float(np.mean(-np.add.reduceat((p*np.log(p)),off[:-1])))}
    save('source-stage',dict(menus=len(roster),source_rows=n,train_menus=int(np.sum(roster[:,7]==1)),
          held_menus=int(np.sum(roster[:,7]==2)),features=NF,teacher_targets=diag))
    print('ready',n,flush=True)

if __name__=='__main__':main()
