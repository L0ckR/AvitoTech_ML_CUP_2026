"""Reproduce the native global 40-batch normalization sample without putting the full corpus in RAM."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from .. import data, learn
from ...architecture_recipe_audit.pilot import f6_model
from ...collab_input import pair
from ...performance_audit.source_holdout import compact
from ... import evaluate as ev, history
from ...train_collab import export as donors
from ....sequential_transducer.data import Shard, parts

HERE=Path(__file__).resolve().parent
JOB=learn.ROOT/'f6-tf93'
BASIS=JOB/'normalization.pt'


def choose():
    excluded=pair.excluded_buyers(); sizes=[]; masks=[]
    for part in parts('train'):
        shard=Shard('train',part)
        sizes.append(shard.size)
        masks.append(~np.isin(shard.uid,excluded))
    borders=np.r_[0,np.cumsum([len(s) for s in sizes])]
    native=data.sources()[1].SplitData.__new__(data.sources()[1].SplitData)
    native.M_np=np.concatenate(sizes)
    eligible=np.flatnonzero(np.concatenate(masks))
    blocks=native.batches(eligible,shuffle=True,rng=np.random.default_rng(0))[:40]
    ids=np.concatenate(blocks)
    if len(eligible)!=3144052 or len(np.unique(ids))!=len(ids):
        raise ValueError('Wrong source roster or duplicated normalization rows')
    p=np.searchsorted(borders[1:],ids,side='right')
    return ids,p,ids-borders[p],blocks,native.M_np[ids]


def subset(sh,selected,bank):
    raw=compact.Shard(part=sh.part,split='train')
    n=sh.size[selected].astype('i8')
    raw.offset=np.r_[0,np.cumsum(n)]; raw.size=n
    at=np.repeat(sh.offset[selected]-raw.offset[:-1],n)+np.arange(raw.offset[-1]);
    for k in ('feed','uid','timestamp','hlen','user',*compact.HIST):
        setattr(raw,k,getattr(sh,k)[selected])
    for k in ('iid','idx','cat','x'):
        setattr(raw,k,getattr(sh,k)[at])
    local,table=history.compact_vectors(raw,bank)
    shape=data.layout(local,('hidx','hcat','htype','hsource'))
    m,h,co,ho,hs,_=shape
    context=data.context_columns('train',sh.part,local,table,shape,None,False)
    pop=donors.read_part(sh.part)[at]
    xt=np.column_stack((np.log1p(pop),context)).astype('f2')
    if xt.shape!=(len(at),28) or not np.isfinite(xt).all():
        raise ValueError('Wrong external native columns')
    ds=data.sources()[1].SplitData.__new__(data.sources()[1].SplitData)
    ds.device=torch.device('cpu');ds.M_np=m;ds.H_np=h;ds.max_hist=256;ds.n_hist=len(hs['hidx']);ds.dom=ds.c_item=None
    ds.has_pos=ds.has_target=False
    for key,v in dict(M=m,H=h,cand_off=co,hist_off=ho,c_emb=local.idx,c_cat=local.cat,c_f=local.x,
                      h_emb=hs['hidx'],h_cat=hs['hcat'],h_et=hs['htype'],h_es=hs['hsource'],user_emb=local.user,
                      user0=local.uid==0,table=table,xt=xt).items():
        setattr(ds,key,torch.as_tensor(v))
    return ds


@torch.no_grad()
def run():
    JOB.mkdir(exist_ok=True)
    card=HERE/'normalization.json'
    if card.exists():
        if ev.sha(BASIS)!=json.loads(card.read_text())['sha']:
            raise ValueError('Wrong saved population moments')
        return
    torch.set_num_threads(2);model=f6_model().eval();bank=learn.train.vectors('train')
    ids,parts_,local,blocks,lengths=choose(); count=0; s=q=None; checked=False
    for part in np.unique(parts_):
        rows=local[parts_==part];raw=learn.train.load_shard('train',int(part));ds=subset(raw,rows,bank)
        if not checked:
            _,reference=data.prepare('train',int(part),bank,'cpu')
            a=ds.gather(np.array([0])); b=reference.gather(rows[:1]); zm=a['cmask']
            torch.testing.assert_close(a['xt'][zm],b['xt'][zm],rtol=0,atol=0)
            torch.testing.assert_close(model.dense(a)[zm],model.dense(b)[zm],rtol=0,atol=1e-6)
            checked=True
        for batch in ds.batches(np.arange(len(rows)),shuffle=False):
            for micro in data.microbatches(ds,batch,2048,32):
                b=ds.gather(micro); x=model.dense(b)[b['cmask']].double()
                a,v=x.sum(0),x.square().sum(0);s=a if s is None else s+a;q=v if q is None else q+v;count+=len(x)
        if (part+1)%128==0:print('Global norm source shards',part+1,flush=True)
    if count!=sum(lengths) or not checked:raise ValueError('Missing candidates in normalization')
    m=s/count; std=(q/count-m.square()).clamp_min(0).sqrt()
    if not torch.isfinite(m).all() or not torch.isfinite(std).all():raise ValueError('Invalid feature moments')
    learn.atomic_pt(BASIS,dict(mean=m.float(),std=std.float(),feeds=len(ids),candidates=count))
    ev.write_report(card,dict(sha=ev.sha(BASIS),feeds=len(ids),candidates=count,coverage_parts=len(np.unique(parts_)),
         batches=list(map(len,blocks)),sample_sha=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
         native_dense_row_parity=True,columns=len(m),source_sha=ev.sha(Path(__file__))))
    print('Normalization complete',len(ids),count,len(m),flush=True)


if __name__=='__main__':run()
