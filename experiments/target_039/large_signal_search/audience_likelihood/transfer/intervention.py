"""Frozen candidate substitution by early category and approximate display frequency."""
import numpy as np
import torch
from .model import WORK,BASE,TAGS,query_data,Model,tensor,setup
from ..stage import BANK,QUERY,CUT,onefile
from ...sequential_transducer.data import vectors


def raw_map(values,keys):
    loc=np.searchsorted(keys,values).clip(0,len(keys)-1)
    return np.where(keys[loc]==values,loc,-1).astype('i4')


def catalogue():
    with np.load(WORK/'train.npz') as z:
        raw,ix=np.unique(z['item'],return_index=True);idx=z['iidx'][ix];cats=z['cat'][ix]
    term=onefile(QUERY,'terms');old=onefile(BANK,'source-timestamp')[onefile(BANK,'shown-doc')]<CUT
    off=onefile(BANK,'shown-ptr')
    d=np.diff(np.r_[0,old.cumsum(dtype='i4')][off]);bins=np.log2(1+d).astype('i2')
    t=raw_map(raw,term);assert (t>=0).all()
    groups={(int(c),int(b)):np.flatnonzero((cats==c)&(bins[t]==b)) for c,b in np.unique(np.column_stack((cats,bins[t])),axis=0)}
    bycat={int(c):np.flatnonzero(cats==c) for c in np.unique(cats)}
    return term,bins,raw,idx,groups,bycat


def intervention_map(z,catdata):
    term,bins,raw,idx,groups,bycat=catdata
    m=raw_map(z['item'],term);b=np.where(m>=0,bins[m],0);cats=z['cat']
    case=cats.astype('i4')*128+b;sel=np.full(len(m),-1,'i4')
    for q in np.unique(case):
        ix=np.flatnonzero(case==q);c,degree=divmod(int(q),128)
        choices=groups.get((c,degree),None)
        if choices is None or len(choices)<2:choices=bycat.get(c,None)
        if choices is None or len(choices)<2:continue
        h=z['item'][ix].astype('u8')*np.uint64(11400714819323198485)
        p=((h>>np.uint64(21))%np.uint64(len(choices))).astype('i4')
        at=choices[p]
        at=np.where(raw[at]==z['item'][ix],choices[(p+1)%len(choices)],at)
        assert (raw[at]!=z['item'][ix]).all()
        sel[ix]=idx[at]
    return sel


def main(arms=('real',)):
    dev=setup();torch.backends.cuda.matmul.allow_tf32=False;catdata=catalogue()
    raw=vectors('train');pc=onefile(BASE,'train-item')
    nets={}
    for arm in arms:
        chk=torch.load(WORK/(arm+'.pt'),map_location=dev,weights_only=True)
        obj=Model().to(dev);obj.load_state_dict(chk['model']);obj.eval();nets[arm]=(obj,chk['mean'].to(dev))
    with torch.inference_mode():
        for tag in TAGS:
            z,h,_=query_data(tag);sel=intervention_map(z,catdata);rows=sel.clip(0);h=tensor(h.copy(),dev)
            hh={a:net.buyer(h)-mean for a,(net,mean) in nets.items()};outs={a:np.zeros(len(sel),'f4') for a in nets}
            for i in range(0,len(sel),32768):
                sl=slice(i,i+32768);u=tensor(z['ctx'][sl].copy(),dev);ii=rows[sl]
                v=tensor(np.column_stack((raw[ii],pc[ii])),dev)
                ok=tensor((sel[sl]>=0)&(z['candvalid'][sl]>0),dev)&(h[u]!=0).any(1)
                for a,(net,_) in nets.items():
                    outs[a][sl]=(8*(hh[a][u]*net.listing(v)).sum(1)*ok).cpu().numpy()
            for a,x in outs.items():np.save(WORK/(tag+'-'+a+'_foreign.npy'),x)


if __name__=='__main__':main()
