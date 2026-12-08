"""Run actual upstream v3/v4 targets, causal encoders and sampled softmax on the W1 CPU batch."""
import ast
import hashlib
import math
import tarfile
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .... import train
from ....population.build import atomic_json
from ..check import ARCHIVE
from .corpus import HERE, WORK, START, END

BLOBS={'seqenc.py':'a071b6eed2c9ad8aec8d001b9d8fef460dd0908d',
       'train.py':'66e8070809d430e5176976fa84ed54245f48022f',
       'build_corpus.py':'c9eae1af0e16657623775f0a4db6e7c85305ece3',
       'build_multi_targets.py':'d5f5a8b7a84e875fe13528654c427412ef7a1178'}


def original():
    ns=dict(torch=torch,nn=nn,np=np,F=F,math=math,nb=SimpleNamespace(prange=range))
    needed={'train.py':{'Items','sampled_softmax','bos_targets'},
            'build_corpus.py':{'targets'},'build_multi_targets.py':{'multi'}}
    with tarfile.open(ARCHIVE) as tar:
        prefix=tar.next().name+'/lab/pretrain/'
        for name,expected in BLOBS.items():
            b=tar.extractfile(prefix+name).read()
            if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=expected:raise ValueError(name)
            if name=='seqenc.py':
                exec(compile(b,prefix+name,'exec'),ns)
            else:
                functions=[n for n in ast.parse(b).body if getattr(n,'name',None) in needed[name]]
                assert len(functions)==len(needed[name])
                # Run dictionary / target functions unchanged, without their parallel JIT decorators.
                for n in functions:n.decorator_list=[]
                exec(compile(ast.Module(functions,[]),prefix+name,'exec'),ns)
    return ns


def batch(ns):
    with np.load(WORK/'sample.npz') as f:
        d=dict(f)
    assert (d['timestamp'][d['roles']==0]<START).all()
    assert ((d['timestamp'][d['roles']==1]>=START)&(d['timestamp'][d['roles']==1]<END)).all()
    ids,q=np.unique(d['item'],return_inverse=True)
    q=q.astype('i4')
    off=d['off']
    fe=np.full(len(q),-1,'i4');new=fe.copy();multi=np.full((len(q),4),-1,'i4')
    ns['targets'](off,q,d['event'],d['source'],fe,new)
    ns['multi'](off,q,d['event'],d['source'],multi)
    bos_fe,bos_new=ns['bos_targets'](off,q,d['event'],d['source'])
    np.testing.assert_array_equal(multi[:,0],fe)
    # Independent backwards target audit for every item in the real local sample.
    for lo,hi in zip(off[:-1],off[1:]):
        history=set()
        for j in range(lo,hi):
            history.add(q[j]);future=q[j+1:hi]
            expected_new=next((v for v in future if v not in history),-1)
            unseen=[v for v,et,es in zip(future,d['event'][j+1:hi],d['source'][j+1:hi]) if et==es==1 and v not in history]
            assert new[j]==expected_new and multi[j].tolist()==(list(dict.fromkeys(unseen))[:4]+[-1]*4)[:4]
    obj=ns['Items'].__new__(ns['Items'])
    G=len(ids)
    vec=np.zeros((G,128),'i1'); mask=np.zeros(G,bool)
    bank=train.vectors('train')
    observed=np.flatnonzero(d['index']>=0)
    _,first=np.unique(q[observed],return_index=True)
    at=observed[first];vec[q[at]]=bank[d['index'][at]];mask[q[at]]=True
    cnt=np.bincount(q,minlength=G)
    slots=np.zeros(G,'i4');slots[cnt>=3]=np.arange(1,1+(cnt>=3).sum())
    category=np.zeros(G,'i1');category[q]=d['category']
    obj.tab=torch.from_numpy(vec);obj.has=torch.from_numpy(mask);obj.cat=torch.from_numpy(category)
    obj.slot=torch.from_numpy(slots);obj.corpus_items=torch.arange(G,dtype=torch.int32)
    obj.cnt_fe=np.bincount(fe[fe>=0],minlength=G);obj.cnt_new=np.bincount(new[new>=0],minlength=G)
    obj.n_id=int(slots.max());obj.set_logq(96,32,128,'cpu')
    chosen=np.flatnonzero(np.isin(np.arange(24),[0,1,12,13]))
    size=np.diff(off)[chosen];n=size.max()
    take=np.minimum(off[chosen,None]+np.arange(n),off[chosen+1,None]-1)
    pad=np.arange(n)>=size[:,None]
    use=~pad
    mat=lambda a: torch.from_numpy(np.ascontiguousarray(a))
    g=np.random.default_rng(501);num=(multi[take]>=0).sum(axis=-1)
    selected=(g.random(size=num.shape)*np.maximum(1,num)).astype('i4')
    sampled=np.take_along_axis(multi[take],selected[:,:,None],axis=-1)[:,:,0]
    tg=[mat(np.column_stack((bos[chosen],np.where(use,raw,-1))).astype('i8'))
        for bos,raw in ((bos_fe,sampled),(bos_new,new[take]))]
    inputs=(mat(q[take]).long(),mat(d['event'][take]).long(),mat(d['source'][take]).long(),mat(use))
    summary=dict(sample_snapshots=len(off)-1,sample_events=len(q),batch_snapshots=len(chosen),batch_tokens=int(size.sum()),
                 sample_distinct_ids=G,sample_learned_id_slots=obj.n_id,positive_fe_positions=int((fe>=0).sum()),
                 positive_new_positions=int((new>=0).sum()),targets_match_slow_reference=True)
    return obj,inputs,tg,summary


def verify(ns,lookup,inputs,tgt,version):
    torch.manual_seed(501)
    is_v4=version=='v4'
    model=ns['SeqEncoder'](lookup.n_id,d=384,nl=4,nh=6,d_id=128 if is_v4 else 64,drop=.05,
                           heads=['fe','new'],id_bias=is_v4)
    model._id_drop=.3
    ids,et,es,valid=inputs
    model.eval()
    with torch.no_grad():
        x=lookup.rep(model,ids,valid)
        h=model.encode(x,et,es)
        x2=x.clone();x2[:,32:]=torch.flip(x2[:,32:],[1])
        h2=model.encode(x2,et,es)
        prefix=float((h[:,:33]-h2[:,:33]).abs().max())
        future=float((h[:,33:]-h2[:,33:]).abs().max())
        assert prefix<1e-6 and future>0
    model.train();h=model.encode(lookup.rep(model,ids,valid,id_drop=.3),et,es)
    y=[];q=[]
    for k,t in zip(('fe','new'),tgt):
        where=t>=0
        hv=h[where];target=t[where]
        chosen=torch.randperm(len(target))[:128]
        y.append(target[chosen]);q.append(model.query(hv[chosen],k))
    pool=torch.cat([y[0][torch.randint(len(y[0]),(96,))],y[1][torch.randint(len(y[1]),(32,))],
                    lookup.corpus_items[torch.randint(len(lookup.corpus_items),(128,))]])
    scale=model.logit_scale.exp().clamp(max=100.)
    losses=[ns['sampled_softmax'](model,lookup,hq,t,pool,scale)[0] for hq,t in zip(q,y)]
    loss=losses[0]+.5*losses[1]
    dense=[p for name,p in model.named_parameters() if not name.startswith(('id_emb','id_bias'))]
    sparse=[p for name,p in model.named_parameters() if name.startswith(('id_emb','id_bias'))]
    op=torch.optim.AdamW(dense,lr=.001/300,weight_decay=.01,betas=(.9,.98))
    sop=torch.optim.SparseAdam(sparse,lr=.01/300)
    old=[p.detach().clone() for p in (model.heads['fe'].weight,model.heads['new'].weight,model.id_emb.weight)]
    loss.backward()
    grad=[float(p.grad.norm()) for p in (model.heads['fe'].weight,model.heads['new'].weight)]
    sgrad=float(model.id_emb.weight.grad.coalesce().values().norm())
    torch.nn.utils.clip_grad_norm_(dense,1.,error_if_nonfinite=True);op.step();sop.step()
    changes=[float((p.detach()-v).abs().max()) for p,v in zip((model.heads['fe'].weight,model.heads['new'].weight,model.id_emb.weight),old)]
    assert all(np.isfinite(x) and x>0 for x in [*grad,sgrad,*changes])
    return dict(dense_parameters=sum(p.numel() for p in dense),id_dim=128 if is_v4 else 64,id_bias=is_v4,
                fe_loss=float(losses[0].detach()),new_loss=float(losses[1].detach()),supervised_per_head=list(map(len,y)),
                shared_negatives=len(pool),both_head_gradients=grad,sparse_gradient=sgrad,max_changes=changes,
                unchanged_prefix_max_abs_error=prefix,changed_suffix_max_abs_error=future)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ns=original();items,inputs,tgt,summary=batch(ns)
    outputs={key:verify(ns,items,inputs,tgt,key) for key in ('v3','v4')}
    report=dict(**summary,encoders=outputs,source_blobs=BLOBS,threads=1,device='cpu',
                differences='24-sequence micro-corpus, inference-time native train history vectors, frequency slots and noise priors internal to the micro-corpus; 256 shared negatives and 128 supervised positions/head on four donor sequences')
    atomic_json(HERE/'encoders.json',report);print(report,flush=True)


if __name__=='__main__':
    main()
