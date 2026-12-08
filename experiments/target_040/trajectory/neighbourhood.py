"""Aggregate other buyers' item vectors along matched near and distant historical transitions."""
import fcntl
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.features.covisitation import source_feeds

from neural_prepare import write_json
from ..full_graph import pool
from ..reference_inputs.blocks import Source, order
from ..reference_inputs.sequence import atomic_array


ROOT = Path(".cache/target040/neighbourhood")
ARMS = ("distant_history","near_history")


@nb.njit(cache=True)
def neighbour(items, embedding, row, end, lo, hi):
    for i in range(row+lo, min(end, row+hi)):
        if items[i]!=items[row] and embedding[i]>=0:
            return embedding[i]
    return -1


@nb.njit(cache=True)
def accumulate(selected, offsets, lengths, item, index, event, source, bank, lookup, count, sums):
    matched=0
    for f in selected:
        start=offsets[f]
        end=start+lengths[f]
        for r in range(start, end-24):
            target=item[r]
            if event[r]!=1 or source[r]!=1 or target<0 or target>=len(lookup):
                continue
            key=lookup[target]
            if key<0:
                continue
            near=neighbour(item,index,r,end,1,5)
            far=neighbour(item,index,r,end,24,32)
            if near<0 or far<0:
                continue
            count[key]+=1
            matched+=1
            for j in range(128):
                sums[key,0,j]+=bank[far,j]
                sums[key,1,j]+=bank[near,j]
    return matched


def audit(sample, off, size, item, idx, event, source, bank, lookup, count, sums):
    observed=accumulate(sample,off,size,item,idx,event,source,bank,lookup,count,sums)
    ref={}
    for f in sample:
        end=off[f]+size[f]
        for r in range(off[f],end-24):
            i=int(item[r])
            if event[r]!=1 or source[r]!=1 or i>=len(lookup) or i<0 or lookup[i]<0:
                continue
            vectors=[]
            for a,b in ((24,32),(1,5)):
                candidates=[j for j in range(r+a,min(r+b,end)) if item[j]!=i and idx[j]>=0]
                if candidates:
                    vectors.append(bank[idx[candidates[0]]].astype("i4"))
            if len(vectors)==2:
                key=int(lookup[i])
                n,v=ref.get(key,(0,np.zeros((2,128),"i4")))
                ref[key]=(n+1,v+np.stack(vectors))
    nonzero=np.flatnonzero(count)
    if not ref or len(ref)!=len(nonzero) or observed!=sum(v[0] for v in ref.values()):
        raise ValueError("Neighbourhood control coverage mismatch")
    for key,(n,v) in ref.items():
        if count[key]!=n or not np.array_equal(sums[key],v):
            raise ValueError("Neighbourhood vectors differ from direct source iteration")
    count[nonzero]=0
    sums[nonzero]=0
    return dict(donor_feeds=len(sample),edges=observed,items=len(ref),integer_vectors_equal=True)


def build():
    train=flatten.read_feeds("train")
    rosters=[flatten.read_feeds(s) for s in ("val","test")]
    banned=np.unique(np.concatenate([r["user_id"].to_numpy() for r in rosters]))
    banned=banned[banned>0]
    donors=source_feeds()
    donors=donors[~np.isin(train["user_id"].to_numpy()[donors],banned)]
    if train["timestamp"].to_numpy()[donors].max()>=min(r["timestamp"].min() for r in rosters):
        raise ValueError("Graph reaches the evaluation period")
    keys=np.unique(np.concatenate([flatten.read_flat(s,"cand_item_id") for s in ("val","test")]))
    lookup=np.full(int(keys[-1])+1,-1,"i4")
    lookup[keys]=np.arange(len(keys),dtype="i4")
    count=np.zeros(len(keys),"i4")
    sums=np.zeros((len(keys),2,128),"i4")
    _,_,off,size=flatten.feed_layout(train)
    fields=[flatten.read_flat("train","hist_"+k) for k in ("item_id","emb_idx","event_type","event_source")]
    bank=flatten.read_item_embeddings("train")
    proof=audit(donors[::max(1,len(donors)//80)],off,size,*fields,bank,lookup,count,sums)
    n=accumulate(donors,off,size,*fields,bank,lookup,count,sums)
    if n!=count.sum(dtype="i8") or count.max()>np.iinfo("i4").max//128:
        raise ValueError("Neighbourhood count overflow or missing edges")
    path=ROOT/"profiles.npy"
    tmp=path.with_suffix(".partial")
    values=np.lib.format.open_memmap(tmp,mode="w+",dtype="f2",shape=sums.shape)
    for lo in range(0,len(keys),8192):
        x=sums[lo:lo+8192].astype("f4")
        values[lo:lo+len(x)]=x/np.linalg.norm(x,axis=2,keepdims=True).clip(1e-6)
    values.flush()
    del values,sums
    tmp.replace(path)
    atomic_array(ROOT/"items.npy",keys)
    atomic_array(ROOT/"counts.npy",count)
    lineage=dict(donors=len(donors),excluded_known_buyers=len(banned),source_events=int(size[donors].sum()),
                 matched_near_far_edges=int(n),query_items=len(keys),items_with_both=int(np.count_nonzero(count)),
                 max_edges_per_item=int(count.max()),audit=proof,source_event_type=1,source_event_source=1,
                 near_older_slots=[1,4],distant_older_slots=[24,31],owner_source="latest eligible train snapshot",
                 source_sha=hashlib.sha256(donors.astype("<i8").tobytes()).hexdigest(),code_sha=pool.digest(Path(__file__)),
                 files={name:pool.digest(ROOT/name) for name in ("items.npy","counts.npy","profiles.npy")})
    write_json(ROOT/"graph.json",lineage)
    print("matched source transitions",n,"items",lineage["items_with_both"],flush=True)


def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-6)


def forecast(split, keys, count, profiles):
    src=Source(split)
    pieces=[]
    supported=0
    for part in order(len(src.n),split):
        fr,cr,_=src.ranges(part)
        with np.load(src.cache(part),allow_pickle=False) as z:
            history=z["history"].astype("f4")
        u=unit(src.values("user_emb",fr).astype("f4"))
        # The fixed context gives more weight to the recent 32 history items.
        query=unit(.7*unit(history)+.3*u)
        owners=np.repeat(np.arange(len(query)),src.n[fr])
        items=src.values("cand_item_id",cr)
        idx=src.values("cand_emb_idx",cr)
        rows=np.searchsorted(keys,items)
        if not np.array_equal(keys[rows],items):
            raise ValueError("Unexpected query item in causal graph")
        values=np.zeros((len(items),2),"f4")
        supported+=int(np.count_nonzero(count[rows]))
        for lo in range(0,len(items),8192):
            sl=slice(lo,min(lo+8192,len(items)))
            ids=idx[sl]
            own=unit(src.bank[np.maximum(ids,0)].astype("f4"))
            own[ids<0]=0.
            context=query[owners[sl]]
            n=count[rows[sl]].astype("f4")
            v=profiles[rows[sl]].astype("f4")
            # Remove the part of the neighbour vector explained by the listing's own content.
            own_context=np.einsum("nd,nd->n",own,context)
            affinity=np.einsum("nad,nd->na",v,context)-np.einsum("nad,nd->na",v,own)*own_context[:,None]
            values[sl]=affinity*(n/(n+4.))[:,None]
        pieces.append(pl.DataFrame(dict(feed_id=np.repeat(src.feeds["feed_id"].to_numpy()[fr],src.n[fr]),
                    item_id=items,**{name:values[:,j] for j,name in enumerate(ARMS)})))
    frame=pl.concat(pieces)
    if (frame.height!={"val":1389971,"test":2904806}[split] or not np.isfinite(frame.select(ARMS).to_numpy()).all()
            or frame.select(pl.struct(pool.KEYS).n_unique()).item()!=frame.height):
        raise ValueError("Invalid direct graph predictions")
    path=ROOT/f"{split}.parquet"
    tmp=path.with_suffix(".partial")
    frame.write_parquet(tmp)
    tmp.replace(path)
    record=dict(model_sha256=pool.digest(ROOT/"graph.json"),prediction_sha256=pool.digest(path),rows=frame.height,
                supported_candidates=supported,coverage=supported/frame.height)
    write_json(path.with_suffix(".json"),record)
    return record


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"graph.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/"graph.json").exists():
            build()
        record=json.loads((ROOT/"graph.json").read_text())
        if record["code_sha"]!=pool.digest(Path(__file__)) or any(pool.digest(ROOT/k)!=v for k,v in record["files"].items()):
            raise ValueError("Stored neighbourhood graph differs from its recipe")
        arrays=[np.load(ROOT/name,mmap_mode="r",allow_pickle=False) for name in ("items.npy","counts.npy","profiles.npy")]
        forecasts={s:forecast(s,*arrays) for s in ("val","test")}
        write_json(Path(__file__).with_name("neighbourhood-source.json"),dict(graph=record,forecasts=forecasts))
        print(forecasts,flush=True)
