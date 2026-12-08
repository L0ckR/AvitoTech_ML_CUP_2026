"""Measure where the held NDCG gap occurs and verify the local test forecast against the template."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data import flatten

from neural_prepare import write_json
from .. import validation
from ..reference_inputs.exposure import OUT as EXPOSURE
from ..swing.measure import ndcg, offsets
from ..swing.replacement import INCUMBENT, PUBLIC
from . import pool


GROUPS = {"length":("5–49","50–119","120–300"), "history":("0","1–63","64–191","192–256"),
          "exposed_share":("0–25%","25–50%","50–75%","75–100%")}


def segments(split):
    feed=flatten.read_feeds(split)
    start,m,_,h=flatten.feed_layout(feed)
    ex=np.load(EXPOSURE/(split+".npy"),mmap_mode="r")
    seen=np.add.reduceat((ex>0).astype("i4"),start)/m
    return feed.select("feed_id","timestamp","user_id").with_columns(
        pl.Series("length",np.searchsorted([50,120],m,side="right")),
        pl.Series("history",np.searchsorted([1,64,192],h,side="right")),
        pl.Series("exposed_share",np.searchsorted([.25,.5,.75],seen,side="left"))).sort("feed_id")


def check_test(src, raw, receipt, val_sha):
    scores=pl.read_parquet(src)
    template=pl.read_parquet(raw/"sample_submission.parquet",columns=pool.KEYS)
    public=json.loads(PUBLIC.read_text())["local_sha256"]
    if (scores.height!=2904806 or scores.schema!={"feed_id":pl.Int32,"item_id":pl.Int32,"score":pl.Float32}
            or not scores.select(pool.KEYS).equals(template) or not scores["score"].is_finite().all()
            or scores.select(pl.struct(pool.KEYS).n_unique()).item()!=scores.height
            or receipt["matching_validation_sha"]!=val_sha or receipt["sha256"]!=pool.digest(src)
            or pool.digest(INCUMBENT)!=public):
        raise ValueError("Test forecast and its validation do not match the official template and receipts")
    ordered=pool.join_exact(scores.sort(pool.KEYS),INCUMBENT,"score","incumbent")
    start,m=offsets(ordered["feed_id"].to_numpy())
    top=[]
    for col in ("score","incumbent"):
        x=ordered[col].to_numpy()
        mx=np.repeat(np.maximum.reduceat(x,start),m)
        top.append(np.minimum.reduceat(np.where(x==mx,np.arange(len(x)),len(x)),start))
    if len(m)!=28595:
        raise ValueError("Test forecast lacks feeds")
    return dict(rows=scores.height,feeds=len(m),keys_and_order_equal_template=True,finite_float32=True,
                unique_keys=True,first_change=int(np.count_nonzero(top[0]!=top[1])),
                tie_convention="highest score, smallest item id",candidate_sha=receipt["sha256"],incumbent_sha=public)


def run(args):
    if args.run is None:
        folder=Path(f".cache/target040/reference-inputs/trees-{args.step}")
        val,dest=folder/"selected-val.parquet",folder/"selected-test.parquet"
        fit=json.loads((folder/"analysis.json").read_text())
        receipt=json.loads(dest.with_suffix(".json").read_text())
        description=dict(step=args.step,tree_selection=fit["selected"])
    else:
        val,dest=args.run/"val.parquet",args.run/"test.parquet"
        fit=json.loads((args.run/"recipe.json").read_text())
        saved=json.loads(dest.with_suffix(".json").read_text())
        if saved["model_sha256"]!=fit["model_sha"]:
            raise ValueError("Validation and test ensemble weights differ")
        receipt=dict(matching_validation_sha=saved["matching_val_sha"],sha256=saved["prediction_sha256"])
        description=dict(ensemble=str(args.run),model_sha=fit["model_sha"])
    if pool.digest(val)!=fit["val_sha"]:
        raise ValueError("Validation predictions differ from the fitted model")
    frame=validation.align(validation.read_labels(args.raw),pl.read_parquet(val))
    f,y,z=(frame[k].to_numpy() for k in ("feed_id","target","score"))
    starts,_=offsets(f)
    feeds=segments("val")
    if not np.array_equal(feeds["feed_id"].to_numpy(),f[starts]):
        raise ValueError("Canonical slate coordinates differ")
    feeds=feeds.join(pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),
                     on="feed_id",how="left",validate="1:1",maintain_order="left")
    test=segments("test")
    new=ndcg(f,y,z)
    old=feeds["issued_swa512"].to_numpy()
    ts,users,ids=(feeds[k].to_numpy() for k in ("timestamp","user_id","feed_id"))
    waves={}
    for wave,mask in (("early",(ts>validation.FIT_END)&(ts<=validation.TUNE_END)),("late",ts>validation.TUNE_END)):
        if mask.sum()!=validation.EXPECTED[wave][0] or not np.isfinite(old[mask]).all():
            raise ValueError("Invalid incumbent wave")
        axes={}
        for name,labels in GROUPS.items():
            axis={}
            for j,label in enumerate(labels):
                use=mask & (feeds[name].to_numpy()==j)
                if not use.any():
                    continue
                pair=pool.pair(new[use],old[use],users[use],ids[use])
                axis[label]=dict(feeds=int(use.sum()),test_feeds=int((test[name].to_numpy()==j).sum()),
                                 baseline=float(old[use].mean()),candidate=float(new[use].mean()),paired=pair,
                                 contribution_to_wave=pair["delta"]*int(use.sum())/int(mask.sum()))
            total=sum(g["contribution_to_wave"] for g in axis.values())
            if abs(total-(new[mask]-old[mask]).mean())>1e-12:
                raise ValueError("Segment contributions do not reproduce the total observed gap")
            axes[name]=axis
        waves[wave]=axes
    check=check_test(dest,args.raw,receipt,fit["val_sha"])
    report=dict(waves=waves,**description,val_sha=fit["val_sha"],test=check)
    write_json(args.output or Path(__file__).with_name(f"segments-{args.step}.json"),report)
    print({wave:{k:(round(v["paired"]["delta"],5),v["feeds"]) for k,v in axis["length"].items()}
           for wave,axis in waves.items()},check,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--step",type=int)
    inputs.add_argument("--run",type=Path,help="Validated ensemble directory")
    p.add_argument("--output",type=Path)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    args=p.parse_args()
    if args.run and args.output is None:
        p.error("Specify a report path for this ensemble")
    run(args)
