"""Freeze two disjoint maps of the same candidate rows without consulting outcomes."""
from pathlib import Path
import json
import sys
import numpy as np
from ....input_information.sequence_negatives.choice_pilot.data import ARCHIVE,WORK as SEQ,normalize
from ....sequential_transducer.data import Shard,parts,vectors
from ....input_information.sequence_negatives.assess import hash64
from ..next_choice.data import WORK as SOURCE

HERE=Path(__file__).parent;WORK=Path('/tmp/avito-semantic-pairs')
PROJ=np.linalg.qr(np.random.default_rng(426688).normal(size=(128,12)))[0].astype('f4')


def save(k,d):
    (HERE/(k+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def maps(ids,cat,v,base,feed):
    # ids must be sorted for a reproducible ties-to-smaller-ID rule.
    assert np.all(ids[1:]>ids[:-1])
    valid=np.any(v,axis=1);sim=v@v.T
    sim[(cat[:,None]!=cat[None,:])|~valid[:,None]|~valid[None,:]]=-2
    np.fill_diagonal(sim,-2.)
    near=sim.argmax(1);ix=np.arange(len(ids))
    first=np.flatnonzero((near[near]==ix)&(near>ix)&(sim[ix,near]>=.90))
    second=near[first]
    coin=hash64(ids[first].astype('u8')+(np.uint64(feed)<<np.uint64(32)))&1
    a=np.where(coin==0,first,second);b=np.where(coin==0,second,first)
    z=b.copy()
    for c1 in np.unique(cat[a]):
        j=np.flatnonzero(cat[a]==c1)
        if len(j)>1:
            ranked=j[np.lexsort((ids[b[j]],base[b[j]]))]
            z[ranked]=b[np.roll(ranked,-1)]
    assert len(np.unique(np.r_[a,b]))==2*len(a) and np.array_equal(np.sort(z),np.sort(b))
    assert np.array_equal(cat[a],cat[z])
    return sim,a,b,z


def sym(x,a,b):
    return np.column_stack(((x[a]+x[b])*.5,abs(x[a]-x[b])))


def design(sim,a,b,cat,base,carry,history,hidden):
    n=len(base);ix=np.arange(n)
    rank=np.empty(n,'f4');rank[np.argsort(-base,kind='stable')]=np.arange(n)/(max(n-1,1))
    d90=(sim>=.9).sum(1);d95=(sim>=.95).sum(1)
    size=np.bincount(cat.astype(int))[cat]
    features=np.column_stack((base-base.mean(),rank,1/(1+rank*n),np.log1p(d90),np.log1p(d95)))
    basic=np.column_stack((np.ones(len(a)),np.full(len(a),np.log1p(n)),np.log1p(size[a]),size[a]/n,
        sym(features,a,b),np.logaddexp(base[a],base[b])-np.logaddexp.reduce(base),
        np.maximum(base[a],base[b])-np.median(base),rank[a]*rank[b]))
    cs=sim[a,b]
    tmp=sim.copy();tmp[a,b]=-2.;tmp[b,a]=-2.
    second=tmp.max(1);second=np.maximum(second,0.)
    geom=np.column_stack((cs,cs**2,np.maximum(cs-.85,0),np.maximum(cs-.95,0),sym(second[:,None],a,b),
                          2*cs-second[a]-second[b],cs*abs(base[a]-base[b]),cs*np.log1p(size[a])))
    # Every member representation comes from the original full unmodified pre-impression menu.
    shared=np.column_stack((history[:,:10],history[:,34],history[:,59:83],carry,hidden))
    static=sym(shared,a,b)
    x=np.column_stack((basic,geom,static,cs[:,None]*static[:,:15])).astype('f4')
    assert np.isfinite(x).all()
    return x,basic.shape[1]


def val():
    d=np.load(ARCHIVE);f,ids,b,off=(d[k] for k in ('f','i','b','off'));feeds=f[off[:-1]]
    history=np.load(SEQ/'val-X.npy',mmap_mode='r')
    allfeat=np.load(ARCHIVE.parent/'features.npy',mmap_mode='r')
    hidden=allfeat[:,:128]@PROJ
    carry=allfeat[:,129:136]
    bank=vectors('val');data=[];seen=np.zeros(len(feeds),bool);nbase=None
    for p in parts('val'):
        sh=Shard('val',p)
        for g,key in enumerate(sh.feed):
            j=np.searchsorted(feeds,key);seen[j]=True;rr=np.arange(off[j],off[j+1])
            step=np.arange(sh.offset[g],sh.offset[g+1]);order=step[np.argsort(sh.iid[step],kind='stable')]
            np.testing.assert_array_equal(ids[rr],sh.iid[order]);cc=sh.cat[order];vv=sh.idx[order];v=normalize(bank[vv.clip(0)]);v[vv<0]=0
            sim,a,e,h=maps(ids[rr],cc,v,b[rr],key)
            if len(a)==0:continue
            X,nbase=design(sim,a,e,cc,b[rr],carry[rr],history[rr],hidden[rr])
            S,nbase2=design(sim,a,h,cc,b[rr],carry[rr],history[rr],hidden[rr])
            assert nbase==nbase2
            data.append((np.full(len(a),j,'i4'),rr[a],rr[e],rr[h],X,S,sim[a,e],sim[a,h]))
    assert seen.all()
    store={name:np.concatenate(col) for name,col in zip(('g','a','b','fake','x','sham_x','cos','sham_cos'),zip(*data))}
    order=np.argsort(store['g'],kind='stable')
    store={k:v[order] for k,v in store.items()}
    np.savez(WORK/'val.npz',**store,basic_n=nbase)
    save('maps',dict(feeds=len(feeds),rows=len(ids),pairs=len(order),exchangeable=int(np.sum(store['b']!=store['fake'])),n_features=int(store['x'].shape[1]),n_basic=int(nbase)))


def source():
    roster=np.load(SOURCE/'roster.npy');bank=vectors('train');out={}
    for tag,code in [('held',2),('fit',1)]:
        tab={'menus':0,'candidate_rows':0,'pair_rows':0,'paired_menus':0,'A_paired':0,'B_paired':0,
              'both_some_pair':0,'A_and_B_each_others_neighbor':0,'original_positive_rows':0,'original_paired_positive_rows':0,
              'original_both_positive_pairs':0}
        part=-1
        for p,g,key,uid,A,B,_,_,n,_,_,_ in roster[roster[:,7]==code]:
            if p!=part:part=p;sh=Shard('train',int(p))
            raw=np.arange(sh.offset[g],sh.offset[g+1]);order=np.argsort(sh.iid[raw],kind='stable');rows=raw[order];vv=sh.idx[rows]
            v=normalize(bank[vv.clip(0)]);v[vv<0]=0
            _,a,b,_=maps(sh.iid[rows],sh.cat[rows],v,np.zeros(len(v)),key)
            paired=np.zeros(len(rows),bool);paired[a]=paired[b]=True
            ap=bool(A in order[paired]);bp=bool(B in order[paired])
            y=sh.target[rows]
            tab['menus']+=1;tab['candidate_rows']+=len(rows);tab['pair_rows']+=len(a)*2;tab['paired_menus']+=bool(len(a))
            tab['A_paired']+=ap;tab['B_paired']+=bp;tab['both_some_pair']+=ap and bp
            tab['A_and_B_each_others_neighbor']+=int(np.any(((order[a]==A)&(order[b]==B))|((order[a]==B)&(order[b]==A))))
            tab['original_positive_rows']+=int(y.sum());tab['original_paired_positive_rows']+=int(y[paired].sum())
            tab['original_both_positive_pairs']+=int(np.sum((y[a]+y[b])==2))
        out[tag]=tab
    save('source-coverage',out)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    {'val':val,'source':source}[sys.argv[1]]()
