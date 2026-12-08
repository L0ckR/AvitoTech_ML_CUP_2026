"""Use the published history-to-slate sampler and pair each history with a length-matched control."""
from dataclasses import replace
from functools import lru_cache
import importlib
from pathlib import Path
import sys

import avito_ranker
import numpy as np
import torch
from avito_ranker.model.batch import Batch, unit_length


@lru_cache(maxsize=1)
def sampler():
    # The authors' archived experiment imports its sibling w5/model.py as the top-level "model".
    root = Path(avito_ranker.__file__).resolve().parents[1]
    w5 = root/"lab/nn_x/w5"
    old = sys.modules.get("model")
    if old is not None and Path(old.__file__).resolve()!=w5/"model.py":
        raise RuntimeError("The published sampler requires the matching lab model")
    sys.path.insert(0,str(w5))
    try:
        return importlib.import_module("lab.nn_x.w12.pseudokd.cd_pseudokd")
    finally:
        sys.path.remove(str(w5))
        if old is None:
            sys.modules.pop("model",None)


def history_permutation(length, valid, owner):
    indices = np.arange(len(valid))
    eligible = indices[valid]
    ordered = eligible[np.argsort(length[eligible],kind="stable")]
    pairs = ordered[:2*(len(ordered)//2)].reshape(-1,2)
    left,right = pairs.T
    ok = owner[left]!=owner[right]
    left,right = left[ok],right[ok]
    indices[left],indices[right] = right,left
    return indices


@torch.no_grad()
def draw(block, real, seed):
    if block.s.split!="train" or real.target is None or real.domain_mix is None:
        raise ValueError("Synthetic slates require source-training rows with logged clicks")
    device = real.device
    ci = block.block.tensors["idx"][real.candidate_row.long()]
    hi = block.block.tensors["hidx"][real.feed_index.long(),:real.history_mask.shape[1]]
    raw_history = block.bank[hi.long().clamp_min(0)].float().masked_fill((hi<0)[...,None],0)
    source = dict(user0=real.is_anonymous,fidx=real.feed_index,M=real.feed_size,H=real.history_length,
        cmask=real.candidate_mask,hmask=real.history_mask,ce_raw=real.candidate_embedding,
        cmiss=real.candidate_no_embedding,ccat=real.candidate_category,cf=real.candidate_numeric,
        he_raw=raw_history,hemb_ok=real.history_has_embedding,hcat=real.history_category,
        het=real.history_event_type,hes=real.history_event_source,ue_raw=real.user_embedding,hidx=hi,
        y=real.target,dom=real.domain_mix)
    generate = torch.Generator(device=device).manual_seed(seed)
    generated,_ = sampler().build_pseudo_batch(source,ci,torch.ones_like(real.is_anonymous),
                                               1.,16,64,63,256,generate)
    if generated is None:
        return None
    p = generated
    size = p["cmask"].shape
    new = Batch(feed_index=p["fidx"],feed_size=p["M"],history_length=p["H"],is_anonymous=p["user0"],
        candidate_mask=p["cmask"],candidate_row=torch.zeros(size,dtype=torch.long,device=device),
        candidate_embedding=p["ce_raw"],candidate_unit=unit_length(p["ce_raw"]),
        candidate_no_embedding=p["cmiss"],candidate_category=p["ccat"],candidate_numeric=p["cf"],
        history_mask=p["hmask"],history_unit=unit_length(p["he_raw"]),history_has_embedding=p["hemb_ok"],
        history_category=p["hcat"],history_event_type=p["het"],history_event_source=p["hes"],
        user_embedding=p["ue_raw"],user_unit=unit_length(p["ue_raw"]),domain_mix=p["dom"],
        inputs=real.inputs.new_zeros((*size,real.inputs.shape[-1])),target=p["y"],
        finetune_extras=real.finetune_extras.new_zeros((*size,real.finetune_extras.shape[-1])))
    feed = new.feed_index.cpu().numpy()
    owners = np.where(block.s.uid[feed]>0,block.s.uid[feed],-1-block.s.feed[feed].astype("i8"))
    valid = p["pseudo_valid"].cpu().numpy()
    perm = history_permutation(new.history_length.cpu().numpy(),valid,owners)
    order = torch.as_tensor(perm,device=device)
    hist = {k:v[order] for k,v in vars(new).items() if k.startswith("history_")}
    shuffled = replace(new,**hist)
    return new,shuffled,p,dict(pseudo_feeds=int(valid.sum()),swapped_histories=int((perm!=np.arange(len(perm))).sum()))


def verify():
    from avito_ranker.data.loader import plan_batches
    from neural_prepare import write_json
    from ..full_graph import context_blocks, context_student, pool
    from ..reference_inputs.blocks import Source, order
    from .dense import history_items

    source = Source("train")
    banned = context_student.exclude_users()
    width = len(context_blocks.CONTEXT)
    totals = dict(feeds=0,pseudo_feeds=0,swapped_histories=0,candidates=0,retained_events=0)
    for part in order(len(source.n),"train")[:3]:
        block = context_blocks.ContextBlock(source,int(part),"cpu",np.zeros(width,"f4"),np.ones(width,"f4"))
        s = block.s
        raw_history = history_items(source,block)
        allowed = np.flatnonzero(~np.isin(s.uid,banned))[:256]
        for i,ids in enumerate(plan_batches(s.size,allowed,max_candidates=2400,max_feeds=32)):
            real = block.gather(ids)
            totals["feeds"] += len(ids)
            row = draw(block,real,int(part)*9811+i)
            if row is None:
                continue
            true,control,meta,counts = row
            for key,n in counts.items():
                totals[key] += n
            for key in ("target","candidate_category","candidate_embedding","candidate_mask","user_embedding"):
                torch.testing.assert_close(getattr(true,key),getattr(control,key),rtol=0,atol=0)
            assert not any(a.any() for a in (true.candidate_numeric,true.inputs,true.finetune_extras,true.user_embedding))
            assert torch.all(true.domain_mix[:,2]==1) and torch.all(true.domain_mix[:,:2]==0)
            assert np.array_equal(np.sort(true.history_length.numpy()),np.sort(control.history_length.numpy()))
            for j in np.flatnonzero(meta["pseudo_valid"].numpy()):
                f,t,g = map(int,(true.feed_index[j],meta["pseudo_t"][j],meta["pseudo_g"][j]))
                begin,end = s.offset[f:f+2]
                h = int(s.hlen[f])
                target = raw_history[f,t]
                assert 0 <= t < 64 and 16 <= g <= 64 and t+g < h
                assert s.htype[f,t]==s.hsource[f,t]==1 and s.hidx[f,t]>=0
                assert target not in raw_history[f,t+1:h] and target not in s.iid[begin:end]
                seen = raw_history[f,:t+g][s.hidx[f,:t+g]>=0]
                keep = (s.target[begin:end]==0)&~np.isin(s.iid[begin:end],seen)
                expected = np.r_[s.hidx[f,t],s.idx[begin:end][keep]]
                n = int(true.feed_size[j])
                assert len(expected)==n and n>=2 and true.target[j,0]==1 and true.target[j].sum()==1
                np.testing.assert_array_equal(true.candidate_category[j,:n],np.r_[s.hcat[f,t],s.cat[begin:end][keep]])
                vectors = source.bank[expected.clip(0)].copy()
                vectors[expected<0] = 0
                np.testing.assert_array_equal(true.candidate_embedding[j,:n],vectors)
                suffix = slice(t+g,h)
                length = h-t-g
                assert true.history_length[j]==length and int(true.history_mask[j].sum())==length
                for tensor,raw in ((true.history_category,s.hcat),(true.history_event_type,s.htype),(true.history_event_source,s.hsource)):
                    np.testing.assert_array_equal(tensor[j,:length],raw[f,suffix])
                vec_ids = s.hidx[f,suffix]
                vectors = source.bank[vec_ids.clip(0)].astype("f4")
                vectors[vec_ids<0] = 0
                torch.testing.assert_close(true.history_unit[j,:length],unit_length(torch.from_numpy(vectors)),rtol=0,atol=0)
                totals["candidates"] += n
                totals["retained_events"] += length
    if totals["pseudo_feeds"] < 300 or totals["swapped_histories"] < .85*totals["pseudo_feeds"]:
        raise ValueError("Insufficient distinct source histories for the paired panel")
    note = dict(**totals,excluded_buyers=len(banned),sampler_sha=pool.digest(Path(sampler().__file__)),
                code_sha=pool.digest(Path(__file__)),gap_positions=[16,64],candidate_source="Original nonclicked slate entries in original order, after the published item filters")
    write_json(Path(__file__).with_name("pseudo-batch.json"),note)
    print(note,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    verify()
