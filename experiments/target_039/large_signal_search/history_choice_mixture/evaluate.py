"""Evaluate two original complete-slate models with a frozen source and chronological calibration."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import train
from .model import Choice,batch
from ..sequential_transducer.batches import batches
from ..sequential_transducer.data import Shard,parts,vectors
from ..retrieved_history_ranker import evaluate as ev,seed_pool
from ..retrieved_history_ranker.transfer_audit.chronological import calibration_data


GRID=(0.,1/16,1/8,1/4,1/2)


@torch.inference_mode()
def forecast(split,stage,keys):
    dest=train.WORK/f"{stage}-{split}.parquet"
    meta=dest.with_suffix(".json")
    weights=train.WORK/f"{stage}.pt"
    revision=dict(weights=train.sha(weights),code=train.sha(Path(__file__)),model=train.sha(train.HERE/"model.py"))
    if dest.exists() and meta.exists():
        existing=json.loads(meta.read_text())
        if existing["source"]!=revision or existing["sha"]!=train.sha(dest):
            raise ValueError("Forecast no longer agrees with its sources")
        return pl.read_parquet(dest)
    state=torch.load(weights,map_location="cpu",weights_only=True)
    if (state["recipe"]["protocol"]!=train.sha(train.HERE/"protocol.md") or state["recipe"]["model"]!=revision["model"]
        or len(state["records"])!=stage):
        raise ValueError("Different trained models")
    nets={k:Choice(k=="conditional").eval() for k in train.ARMS}
    for k,model in nets.items():
        model.load_state_dict(state["arms"][k],strict=True)
    bank=vectors(split)
    frames=[]
    for p in parts(split):
        s=Shard(split,p)
        logits={k:np.full(len(s.iid),np.nan,"f4") for k in nets}
        for ids in batches(s,np.arange(len(s)),32,np.random.default_rng(0),False):
            b=batch(s,ids,bank)
            valid=~b["pad"].numpy()
            rows=(s.offset[ids,None]+np.arange(valid.shape[1]))[valid]
            for k,model in nets.items():
                logits[k][rows]=model(b).numpy()[valid]
        if any(not np.isfinite(a).all() for a in logits.values()):
            raise ValueError("Missing candidate predictions")
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,**logits)))
    frame=pl.concat(frames).sort(ev.KEY)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Different candidate menu")
    tmp=dest.with_suffix(".partial")
    frame.write_parquet(tmp)
    os.replace(tmp,dest)
    ev.write_report(meta,dict(source=revision,sha=train.sha(dest),rows=len(keys)))
    return frame


def merge(base, raw, offsets, w):
    return ev.mixture(base,raw,ev.standardized(base,offsets),ev.standardized(raw,offsets),w)


def judge_all(keys, y, mask, scores, judge):
    args=[keys[k].to_numpy()[mask] for k in ev.KEY]
    return {k:ev.assess(v[mask],*args,y[mask],judge) for k,v in scores.items()}


def validate(stage):
    with np.load(ev.DATA) as pack:
        d=dict(pack)
    keys,off=seed_pool.canonical("val")
    logits=forecast("val",stage,keys)
    values={k:logits[k].to_numpy() for k in train.ARMS}
    judge=ev.official_scorer()
    cal=np.repeat(d["cal"],np.diff(off))
    kc,yc,oc,parents=calibration_data()
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Validation and calibration have different coordinates")
    inner=parents["chronological_refit"]
    curve={}
    for k,v in values.items():
        curve[k]=[ev.assess(merge(inner,v[cal],oc,w),kc["feed_id"].to_numpy(),kc["item_id"].to_numpy(),
                            yc,judge)["summary"]["ndcg"] for w in GRID]
    weight=GRID[int(np.argmax(curve["conditional"]))]
    selection=dict(stage=stage,weight=weight,grid=GRID,cal=curve,model_sha=train.sha(train.WORK/f"{stage}.pt"))
    ev.write_report(train.HERE/f"selection-{stage}.json",selection)
    base=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    predictions=dict(parent=base,**{k:merge(base,v,off,weight) for k,v in values.items()})
    source=judge_all(keys,d["y"],np.ones(len(keys),bool),values,judge)
    waves={}
    swa_archive=Path(ev.HERE)/"weight_average/segment_gap/per-feed.parquet"
    swa=pl.read_parquet(swa_archive,columns=["feed_id","issued_swa512"]).sort("feed_id")
    np.testing.assert_array_equal(swa["feed_id"].to_numpy(),d["f"][off[:-1]])
    for w in ("early","late"):
        mask=np.repeat(d[w],np.diff(off))
        scores=judge_all(keys,d["y"],mask,predictions,judge)
        vs={k:ev.compare(scores["conditional"],scores[k],d["y"][mask]) for k in ("parent","pooled")}
        waves[w]=dict(ndcg={k:v["summary"]["ndcg"] for k,v in scores.items()},
                standalone={k:float(v["ndcg"][d[w]].mean()) for k,v in source.items()},versus=vs,
                vs_swa512=float((scores["conditional"]["ndcg"]-swa["issued_swa512"].to_numpy()[d[w]]).mean()))
    ok=stage==train.STAGES[-1] and all(a["delta"]>0 for row in waves.values() for a in row["versus"].values())
    result=dict(stage=stage,source_all={k:v["summary"]["ndcg"] for k,v in source.items()},waves=waves,
                selected_weight=weight,eligible=ok,reference_public=ev.PUBLIC,public=None)
    ev.write_report(train.HERE/f"validation-{stage}.json",result)
    print("History choice",stage,result["source_all"],weight,{w:v["versus"]["parent"]["delta"] for w,v in waves.items()},flush=True)
    if ok:
        kt,_=seed_pool.canonical("test")
        df=forecast("test",stage,kt).select(*ev.KEY,pl.col("conditional").alias("score"))
        path=train.WORK/f"{stage}-conditional-test.parquet"
        df.write_parquet(path)
        out=ev.build_test(path,train.HERE/"submission-history-choice-mixture.parquet",weight)
        ev.write_report(train.HERE/"submission.json",dict(**out,validation_sha=train.sha(train.HERE/f"validation-{stage}.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=int,choices=train.STAGES)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for stage in ([args.stage] if args.stage else train.STAGES):
        while not (train.WORK/f"{stage}.pt").exists():
            time.sleep(12)
        validate(stage)
