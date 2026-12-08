"""Exercise the original cvnd v9 network and source context kernels on two official feeds."""
import base64
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from .. import train

ROOT=Path("/tmp/avito-v9-cpu-reference")
SHA={
    "model":("v9_model.py","d408e84f9fe41498d0a35b5452069a547585de83"),
    "data":("v9_data.py","d2c13efb67d740dafbc9b4c695459fe234bf0590"),
    "context":("avito_ranker/features/feed_context.py","20eaabf99defc29297dca8e3bf17cc3658336b56"),
    "store":("avito_ranker/features/store.py","37523da90cd2660ae18cdd3a03f338b010cfa51b"),
    "names":("avito_ranker/features/names.py","19684e1970dd2044ca0c4462a9471f2ee16de8d4"),
}


def sources(fetch=False):
    for key,(rel,digest) in SHA.items():
        dst=ROOT/rel
        cached=Path(f"/tmp/avito-graph-author-{key}.json")
        if dst.is_file():
            data=dst.read_bytes()
        elif cached.is_file():
            data=base64.b64decode(json.loads(cached.read_text())["content"])
        elif fetch:
            from urllib.request import urlopen
            url="https://api.github.com/repos/hivaze/avito-personal-ranking-2026/git/blobs/"+digest
            with urlopen(url,timeout=20) as response:
                data=base64.b64decode(json.load(response)["content"])
        else:
            raise FileNotFoundError(f"Missing pinned {key} source. Run with --fetch-source.")
        if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=digest:
            raise ValueError("Different source "+key)
        if not dst.is_file():
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(data)
    sys.path.insert(0,str(ROOT))
    from avito_ranker.features import feed_context, names
    import v9_model, v9_data
    return v9_model,v9_data,feed_context,names


@torch.no_grad()
def main(fetch=False):
    lib,data,ctx,names=sources(fetch)
    torch.set_num_threads(1)
    torch.manual_seed(23)
    s=train.load_shard("val",0)
    ids=np.array([np.flatnonzero((s.size>=lo)&(s.size<=hi)&(s.hlen>=128))[0]
                  for lo,hi in ((25,40),(95,115))])
    m=s.size[ids].astype("i8")
    h=s.hlen[ids].astype("i8")
    co=np.r_[0,m.cumsum()[:-1]]
    ho=np.r_[0,h.cumsum()[:-1]]
    ci=np.concatenate([np.arange(s.offset[i],s.offset[i+1]) for i in ids])
    hist={k:np.concatenate([getattr(s,k)[i,:s.hlen[i]] for i in ids]) for k in ("hidx","hcat","htype","hsource")}
    c_global=s.idx[ci]
    h_global=hist["hidx"]
    both=np.concatenate([c_global,h_global])
    keys=np.unique(both[both>=0])
    index=np.where(both<0,-1,np.searchsorted(keys,both)).astype("i8")
    cidx,hidx=np.split(index,[len(ci)])
    table=np.array(train.vectors("val")[keys],order="C")
    arrays=dict(cand_emb_idx=cidx,hist_emb_idx=hidx,user_emb=s.user[ids],hist_event_type=hist["htype"],
                cand_f1=s.x[ci,0].astype("f4"))
    feeds=pl.DataFrame(dict(cand_off=co,M=m,hist_off=ho,H=h))
    with ExitStack() as st:
        for key,func in dict(read_feeds=lambda _:feeds,read_item_embeddings=lambda _:table,
                             read_flat=lambda _,key,**kw:arrays[key],n_candidates=lambda _:len(ci)).items():
            st.enter_context(patch.object(ctx,key,func))
        context=ctx.build_feed_context("val")
    # Official named views. Eight cross-user inputs use our train-only chronological
    # donor corpus. The published source instead draws on multiple splits.
    counts=np.load(train.WORK/"event-counts/val-000.npy",mmap_mode="r")[ci]
    seq=np.load(train.WORK/"seq-covisits-full/val-000.npy",mmap_mode="r")[ci]
    pop=np.column_stack([seq[:,:3],counts.sum(1),counts[:,:4]])
    source_views=names.POPULARITY_INPUTS+names.FEED_CONTEXT_INPUTS
    columns=np.column_stack([np.log1p(np.maximum(pop,0)),*[
        np.nan_to_num(context[k],nan=0.).clip(-10,10) for k in names.FEED_CONTEXT_INPUTS]])
    ds=data.SplitData.__new__(data.SplitData)
    ds.device=torch.device("cpu")
    ds.M_np,ds.H_np,ds.max_hist,ds.n_hist=m,h,256,len(hidx)
    ds.has_pos,ds.has_target=False,True
    ds.dom,ds.c_item=None,None
    for k,a in dict(M=m,H=h,cand_off=co,hist_off=ho,c_emb=cidx,c_cat=s.cat[ci],c_f=s.x[ci],
                    h_emb=hidx,h_cat=hist["hcat"],h_et=hist["htype"],h_es=hist["hsource"],
                    user_emb=s.user[ids],user0=s.uid[ids]==0,c_tgt=s.target[ci],table=table,
                    xt=columns.astype("f2")).items():
        setattr(ds,k,torch.tensor(a))
    model=lib.Ranker(d=128,heads=4,hist_layers=1,blocks=2,drop=.1,use_hist=True,use_set=True,
                     use_pos_tower=False,aux_pos=True,ff=2,sim_bias=1,domain=True,
                     xt_names=list(source_views),xt_rel=[0,3],n_dense=lib.N_DENSE+2+len(source_views)+4).eval()
    batch=ds.gather(np.arange(len(ids)))
    x=model.dense(batch)
    score=model(batch,x)
    mask=batch["cmask"]
    if not torch.isfinite(x).all() or not torch.isfinite(score[mask]).all():
        raise ValueError("Nonfinite real feed")
    original=score.clone()
    batch.pop("y")
    torch.testing.assert_close(model(batch,model.dense(batch)),original,rtol=0,atol=0)
    shape=dict(feed_ids=s.feed[ids].tolist(),sizes=m.tolist(),history=h.tolist(),pad=list(mask.shape),
               dense=list(x.shape),finite_scores=int(mask.sum()),parameters=sum(p.numel() for p in model.parameters()),
               score_abs_max=float(score[mask].abs().max()),no_label_forward_exact=True)
    result=dict(stage="random initialization, no supervised training",source_git_blobs=SHA,
                native_context_columns=len(context),context_with_finite_raw_rows={k:int(np.isfinite(v).sum()) for k,v in context.items()},
                chronological_non_author_donor_columns=list(names.POPULARITY_INPUTS),donor_rows_nonzero=int((pop>0).any(1).sum()),
                loss_or_leaderboard_estimate=False,**shape)
    Path(__file__).with_name("v9-cpu.json").write_text(json.dumps(result,indent=2)+"\n")
    print(shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch-source",action="store_true",help="Fetch any missing public source file by Git hash")
    main(p.parse_args().fetch_source)
