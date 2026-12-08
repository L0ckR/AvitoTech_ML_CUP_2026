"""One complete source shard for the historical v9 ranker."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from .. import train
from ..domain import exploration
from ..history import CACHE as HISTORY_CACHE, compact_vectors
from ..performance_audit.v9_cpu import sources
from ..train_collab.probe_data import original
from . import context_cache


def source_model():
    lib, _, _, names = sources()
    view = names.POPULARITY_INPUTS + names.FEED_CONTEXT_INPUTS
    return lib.Ranker(d=128, heads=4, hist_layers=1, blocks=2, drop=.1, use_hist=True, use_set=True,
                      use_pos_tower=False, aux_pos=True, ff=2, sim_bias=1, domain=True,
                      xt_names=list(view), xt_rel=[0,3], n_dense=lib.N_DENSE+2+len(view)+4)


def layout(loc, fields):
    m=np.asarray(loc.size,dtype="i8")
    h=np.asarray(loc.hlen,dtype="i8")
    co=loc.offset[:-1].astype("i8")
    ho=np.r_[0,h.cumsum()[:-1]]
    valid=np.arange(loc.hidx.shape[1])[None,:]<h[:,None]
    hist={k:np.ascontiguousarray(getattr(loc,k)[valid]) for k in fields}
    cidx=np.asarray(loc.idx,dtype="i8")
    hidx=hist["hidx"].astype("i8")
    arrays=dict(cand_emb_idx=cidx,hist_emb_idx=hidx,user_emb=loc.user,hist_event_type=hist["htype"],
                cand_f1=np.ascontiguousarray(loc.x[:,0]))
    return m,h,co,ho,hist,arrays


def context_columns(split, part, loc, table, shape, context_root, write_context):
    _, _, ctx, names=sources()
    m,h,co,ho,_,arrays=shape
    n_rows=len(arrays["cand_emb_idx"])
    if write_context and context_root is None:
        raise ValueError("Writing v9 context requires a cache directory")
    dst=context_cache.path(context_root,split,part) if context_root is not None else None
    use_cache=dst is not None and dst.is_file()
    expected=None
    if use_cache or write_context:
        expected=context_cache.inputs(split,part,loc,table,m,h,arrays,names.FEED_CONTEXT_INPUTS)
    if use_cache:
        context_values=context_cache.read(dst,expected)
    else:
        feeds=pl.DataFrame(dict(cand_off=co,M=m,hist_off=ho,H=h))
        with ExitStack() as st:
            for key,func in dict(read_feeds=lambda _:feeds, read_item_embeddings=lambda _:table,
                                 read_flat=lambda _,key,**kw:arrays[key], n_candidates=lambda _:n_rows).items():
                st.enter_context(patch.object(ctx,key,func))
            context=ctx.build_feed_context(split)
        context_values=np.empty((n_rows,20),"f2")
        for j,name in enumerate(names.FEED_CONTEXT_INPUTS):
            context_values[:,j]=np.nan_to_num(context.pop(name),nan=0.).clip(-10,10)
        if context:
            raise ValueError("Unexpected v9 context field")
        if write_context:
            context_cache.write(dst,context_values,expected)
    return context_values


def stage_context(split, part, bank, root):
    """Build or validate one cache on CPU, without donors, labels or device tensors."""
    tail=HISTORY_CACHE/split/f"{int(part):03d}.npz"
    raw=train.load_shard(split,part,cache_root=HISTORY_CACHE if tail.is_file() else None)
    loc,table=compact_vectors(raw,bank)
    shape=layout(loc,("hidx","htype"))
    context_columns(split,part,loc,table,shape,root,True)
    return context_cache.path(root,split,part)


def prepare(split, part, bank, device, context_root=None):
    _, data, _, _ = sources()
    raw = train.load_shard(split, part)
    loc, table = compact_vectors(raw, bank)
    shape=layout(loc,("hidx","hcat","htype","hsource"))
    m,h,co,ho,hist,arrays=shape
    n_rows=len(arrays["cand_emb_idx"])
    context_values=context_columns(split,part,loc,table,shape,context_root,False)
    pop=original(split,part)
    if pop.shape!=(n_rows,8) or not np.isfinite(pop).all() or pop.min()<0:
        raise ValueError(f"Incorrect chronological donor inputs at {split}-{part}")
    cols=np.empty((n_rows,28),"f2")
    cols[:,:8]=np.log1p(pop)
    cols[:,8:]=context_values
    if not np.isfinite(cols).all():
        raise ValueError("Invalid v9 external inputs")
    ds=data.SplitData.__new__(data.SplitData)
    ds.device=torch.device(device)
    ds.M_np,ds.H_np,ds.max_hist,ds.n_hist=m,h,256,len(hist["hidx"])
    ds.has_pos,ds.has_target=split=="train",split!="test"
    ds.dom,ds.c_item=None,None
    fields=dict(M=m,H=h,cand_off=co,hist_off=ho,c_emb=loc.idx,c_cat=loc.cat,c_f=loc.x,
                h_emb=hist["hidx"],h_cat=hist["hcat"],h_et=hist["htype"],h_es=hist["hsource"],
                user_emb=loc.user,user0=loc.uid==0,table=table,xt=cols)
    if ds.has_target:fields["c_tgt"]=loc.target
    if ds.has_pos:
        fields["c_pos"]=loc.pos
        p=exploration(raw)
        if p.shape!=m.shape or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
            raise ValueError("Invalid source probabilities")
        fields["dom"]=np.column_stack((1.-p,p,np.zeros_like(p)))
    for k,v in fields.items():
        setattr(ds,k,torch.tensor(v,device=device))
    return raw,ds


def microbatches(ds, ids, max_slots, max_feeds):
    """Deterministic memory cap inside one original effective update."""
    width=((int(ds.M_np[ids].max())+15)//16)*16
    capacity=max(1,min(max_feeds,max_slots//width))
    return [ids[j:j+capacity] for j in range(0,len(ids),capacity)]
