"""Candidate features for grouped full-network adaptation, in the original order of each val/test shard."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import monotonic
from unittest.mock import patch

import numpy as np
import polars as pl

from .. import evaluate as ev, train
from ..event_counts import build as counts
from ..seq_covisits.full import build as seq
from ..trajectory_extras import export as trajectory


HERE=Path(__file__).resolve().parent
WORK=train.WORK/"grouped-adaptation-context"
CONTEXT=("ctx_nd_hcent","ctx_nd_knn_f1","ctx_nd_knn_h","ctx_nd_knn_h_dev","ctx_nd_knn_u",
         "ctx_nd_knn_u_dev","ctx_nd_max","ctx_nd_top5h","ctx_nd_top5u","ctx_nd_ucent")
COUNTS=("log1p_other_buyer_history_total",*("log1p_"+n for n in counts.NAMES))
SEQUENCE=tuple("log1p_"+n for n in seq.FIELDS[:3])
RELATIVE=("other_buyer_total_zsl","other_buyer_total_gap","seq_invd20_average_rank")
NAMES=(*CONTEXT,*COUNTS,*SEQUENCE,*RELATIVE,*trajectory.FIELDS)


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view("u1")).hexdigest()


def key_sha(sh):
    keys=np.column_stack((np.repeat(sh.feed,sh.size),sh.iid)).astype("<i4")
    return sha(keys)


def context_path(sh):
    return WORK/sh.split/f"{int(sh.part):03d}.npz"


def stage_context(split,part,bank):
    from ..history import compact_vectors
    from ..v9_stream import data
    from ..performance_audit.v9_cpu import sources
    _,_,ctx,defs=sources()
    if tuple(defs.FEED_CONTEXT_INPUTS[:10])!=CONTEXT:
        raise ValueError("Unexpected author context ordering")
    raw=train.load_shard(split,part)
    dst=context_path(raw)
    if dst.exists():
        return raw
    loc,table=compact_vectors(raw,bank)
    m,h,co,ho,_,a=data.layout(loc,("hidx","htype"))
    f=pl.DataFrame(dict(cand_off=co,M=m,hist_off=ho,H=h))
    with ExitStack() as stack:
        for key,getter in dict(read_feeds=lambda _:f,read_item_embeddings=lambda _:table,
                               read_flat=lambda _,k,**kw:a[k],n_candidates=lambda _:len(loc.iid)).items():
            stack.enter_context(patch.object(ctx,key,getter))
        out=ctx.build_neighbours(split)
    values=np.column_stack([np.nan_to_num(out[n],nan=0.).clip(-10,10) for n in CONTEXT]).astype("<f2")
    dst.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
        np.savez(tmp,values=values,keys=key_sha(raw),checksum=sha(values))
        tmp.flush()
        try:
            os.link(tmp.name,dst)
        except FileExistsError:
            with np.load(dst) as cur:
                if str(cur["checksum"])!=sha(values) or str(cur["keys"])!=key_sha(raw):
                    raise ValueError("Different concurrent context export")
    return raw


def context_values(sh):
    with np.load(context_path(sh),allow_pickle=False) as card:
        ctx=card["values"]
        if (ctx.dtype!=np.float16 or ctx.shape!=(len(sh.iid),len(CONTEXT)) or
            str(card["keys"])!=key_sha(sh) or str(card["checksum"])!=sha(ctx)):
            raise ValueError("Unexpected context coordinates, feature order or values")
        return ctx


def relative(total, cv, offsets):
    out=np.empty((len(total),3),"f4")
    for start,end in zip(offsets[:-1],offsets[1:]):
        n=end-start
        t=total[start:end]
        z=(t.astype("f8")-t.mean(dtype="f8"))/(t.std(dtype="f8")+1e-9)
        out[start:end,0]=np.sign(z)*np.log1p(np.abs(z))
        out[start:end,1]=t-t.max()
        if n==1 or np.all(cv[start:end]==cv[start]):
            out[start:end,2]=.5
            continue
        order=np.argsort(cv[start:end])
        sorted_cv=cv[start:end][order]
        edges=np.r_[0,np.flatnonzero(sorted_cv[1:]!=sorted_cv[:-1])+1,n]
        mid=(edges[:-1]+edges[1:]-1)*.5/(n-1)
        out[start+order,2]=np.repeat(mid,np.diff(edges))
    return out


def matrix(shard):
    """Return [native candidates, NAMES] float32. No labels, positions or fit statistics."""
    if shard.split not in ("val","test"):
        raise ValueError("Use official val/test native shards")
    ctx=context_values(shard)
    suffix=f"{shard.split}-{int(shard.part):03d}.npy"
    typed=np.load(counts.WORK/suffix,mmap_mode="r")
    cov=np.load(seq.WORK/suffix,mmap_mode="r")
    if typed.shape!=(len(ctx),10) or cov.shape!=(len(ctx),4) or (typed<0).any() or (cov<0).any():
        raise ValueError("Causal donor statistics differ from the native shard")
    total=typed.sum(axis=1,dtype=np.float32)
    encoder=trajectory.read_matrix(shard)
    rel=relative(total,cov[:,0],shard.offset)
    out=np.column_stack((ctx,np.log1p(total),np.log1p(typed),np.log1p(cov[:,:3]),rel,encoder)).astype("f4",copy=False)
    if out.shape!=(len(ctx),len(NAMES)) or not np.isfinite(out).all():
        raise ValueError("Invalid dense fine-tuning inputs")
    return np.ascontiguousarray(out)


def stage(split):
    started=monotonic()
    bank=train.vectors(split)
    manifest=[]
    all_keys=[]
    total=0
    for part in train.parts(split):
        sh=stage_context(split,part,bank)
        out=matrix(sh)
        total+=len(sh)
        all_keys.append(trajectory.native_keys(sh))
        manifest.append(dict(part=int(part),rows=len(out),keys=key_sha(sh),values=sha(out),
                             context_file=ev.sha(context_path(sh)),bytes=context_path(sh).stat().st_size))
        if (int(part)+1)%16==0:
            print(split,int(part)+1,"of 64",round(monotonic()-started,2),flush=True)
    from .. import seed_pool
    keys,_=seed_pool.canonical(split)
    if not pl.concat(all_keys).sort(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Output candidate keys differ from the official split")
    report=dict(split=split,columns=list(NAMES),feeds=total,rows=sum(m["rows"] for m in manifest),
                bytes=sum(m["bytes"] for m in manifest),seconds=monotonic()-started,parts=manifest)
    ev.write_report(HERE/f"inputs-{split}.json",report)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split",nargs="+",choices=("val","test"))
    for split in cli.parse_args().split:
        d=stage(split)
        print(split,d["rows"],d["bytes"],d["seconds"],flush=True)
