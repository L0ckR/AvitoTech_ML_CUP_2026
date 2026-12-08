"""Regenerate all slate-dependent inputs of the graph ranker on a uniform subset."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.large_signal_search.retrieved_history_ranker import extras, inputs
from neural_prepare import write_json
from .. import raw_shards
from ..donors import DonorIndex, NAMES
from ..full_graph import train
from .objective import sample_view


@torch.no_grad()
def draw(batch,seed,fraction=.75):
    if batch.inputs.shape[-1]!=len(inputs.NAMES)+len(NAMES):
        raise ValueError("Uniform subsets require the native graph input view")
    generator=torch.Generator(device=batch.device).manual_seed(seed)
    keep=sample_view(batch.candidate_mask,generator,fraction)
    sizes=keep.sum(1)
    indices=torch.arange(keep.shape[1],device=batch.device).expand_as(keep)
    slots=indices.masked_fill(~keep,keep.shape[1]).sort(1).values[:,:int(sizes.max())]
    mask=slots<keep.shape[1]
    slots=slots.masked_fill(~mask,0)
    rows=torch.arange(len(sizes),device=batch.device)[:,None]

    def select(values,fill=0):
        result=values[rows,slots]
        return result.masked_fill(~(mask if result.ndim==2 else mask[...,None]),fill)

    unit=select(batch.candidate_unit)
    category=select(batch.candidate_category)
    numeric=select(batch.candidate_numeric)
    absent=select(batch.candidate_no_embedding,True)
    raw=dict(pad=~mask,idx=-absent.long(),hpad=~batch.history_mask,hidx=batch.history_has_embedding.long()-1,
             cat=category,hcat=batch.history_category,user=batch.user_embedding,x=numeric)
    local=extras.dense_extra(raw,unit,batch.history_unit,unit@batch.history_unit.transpose(1,2))
    graph=select(batch.inputs[...,len(inputs.NAMES):])
    # The native half-precision midranks preserve all ties and strict order for at most 300 items.
    # Re-rank these three columns within the subset; the remaining seven are item / history counts.
    for j in (3,4,5):
        old=graph[...,j]
        below=((old[:,None,:]<old[:,:,None])&mask[:,None,:]).sum(-1)
        equal=((old[:,None,:]==old[:,:,None])&mask[:,None,:]).sum(-1)
        graph[...,j]=((below+.5*equal)/sizes[:,None]).half().float().masked_fill(~mask,0)
    view=replace(batch,feed_size=sizes,candidate_mask=mask,candidate_row=select(batch.candidate_row),
                 candidate_embedding=select(batch.candidate_embedding),candidate_unit=unit,candidate_no_embedding=absent,
                 candidate_category=category,candidate_numeric=numeric,inputs=torch.cat([local,graph],-1),
                 target=None,position=None,finetune_extras=None)
    return view,slots


@torch.inference_mode()
def audit():
    from experiments.target_039.large_signal_search.sequential_transducer.stage import CC, X
    from ..full_graph import pool

    torch.set_num_threads(2)
    root=Path(".cache/target040/raw/competition")
    path=sorted((root/"val/impressions").glob("part-*.parquet"))[0]
    raw=pl.read_parquet(path).head(48)
    bank=raw_shards.vectors(root,"val")
    donors=DonorIndex()
    def native(table):
        s=raw_shards._RawShard("val",0,path,table,len(bank))
        block,lut=train.compact_block(s,bank,"cpu")
        b=inputs.convert(block,np.arange(len(s)),lut)
        graph=torch.tensor(donors.for_shard(s,cache=False))[b.candidate_row].float().clamp(-10,10)
        return replace(b,inputs=torch.cat([b.inputs,graph.masked_fill(~b.candidate_mask[...,None],0)],-1))
    base=native(raw)
    cut,slots=draw(base,1531)
    counts=cut.feed_size.tolist()
    selected=[row[:n].tolist() for row,n in zip(slots,counts,strict=True)]
    reduced=raw.with_columns(*[pl.Series(k,[[arr[j] for j in ids] for arr,ids in zip(raw[k],selected,strict=True)],
                                          dtype=raw.schema[k]) for k in [*CC.values(),*X,"target"]])
    expected=native(reduced)
    model=train.make_model(192,601,"cpu").eval()
    weight=Path(".cache/target040/graph192-601/mean-544.pt")
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["model"])
    mask=cut.candidate_mask
    for field in ("candidate_unit","candidate_embedding","candidate_numeric","inputs"):
        torch.testing.assert_close(getattr(cut,field)[mask],getattr(expected,field)[mask],atol=1e-6,rtol=1e-6,equal_nan=True)
    dense=model.dense_features(cut)
    truth=model.dense_features(expected)
    torch.testing.assert_close(dense[mask],truth[mask],atol=2e-6,rtol=2e-6)
    pred=model(cut,dense)
    reference=model(expected,truth)
    torch.testing.assert_close(pred[mask],reference[mask],atol=3e-6,rtol=2e-6)
    perturbed,_=draw(replace(base,target=1-base.target,position=None),1531)
    torch.testing.assert_close(perturbed.candidate_row,cut.candidate_row,rtol=0,atol=0)
    torch.testing.assert_close(perturbed.inputs[mask],cut.inputs[mask],rtol=0,atol=0,equal_nan=True)
    full=model(base,model.dense_features(base)).gather(1,slots)
    tv=.5*(full.masked_fill(~mask,-1e4).softmax(1)-pred.masked_fill(~mask,-1e4).softmax(1)).abs().sum(1)
    report=dict(feeds=len(raw),original_candidates=int(base.feed_size.sum()),retained_candidates=int(mask.sum()),
                graph_sha=donors.signature,teacher_sha=pool.digest(weight),retained_counts=counts,
                max_dense_error=float((dense[mask]-truth[mask]).abs().max()),max_logit_error=float((pred[mask]-reference[mask]).abs().max()),
                mean_teacher_total_variation=float(tv.mean()),max_teacher_total_variation=float(tv.max()),
                retained_ids_label_invariant=torch.equal(perturbed.candidate_row,cut.candidate_row))
    write_json(Path(__file__).with_name("graph-subset-check.json"),report)
    print(report,flush=True)


if __name__=="__main__":
    audit()
