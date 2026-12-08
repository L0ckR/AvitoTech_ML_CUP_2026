"""Choose a convex score correction on early requests and evaluate later requests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..fdx_pilot.blend import serialize_submission, TEMPLATE
from .fit import FLAT, OUT

WEIGHTS = (0., .05, .1, .2, .35, .5)
TRACKS = {
    "archived20": ".cache/target040/fdx-20pct/fdx-{}.npy",
    "fullwarm": ".cache/target040/dec04_stack/residual-{}.npy",
}


def data(split):
    f=pl.read_parquet(FLAT/split/"feeds.parquet")
    n=f["M"].to_numpy()
    idx=f["cand_off"].to_numpy()
    assert np.array_equal(idx,np.cumsum(n)-n)
    return f,idx,n


def normalize(x,off,n):
    if len(x)!=n.sum() or not np.isfinite(x).all():
        raise ValueError("Invalid candidate scores")
    group=np.repeat(np.arange(len(n)),n)
    z=x.astype("f8")-(np.add.reduceat(x.astype("f8"),off)/n)[group]
    return (z/np.maximum(np.sqrt(np.add.reduceat(z*z,off)/n)[group],1e-5)).astype("f4")


def run(arms):
    table,off,n=data("val")
    ts=table["timestamp"].to_numpy()
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    labels=np.load(FLAT/"val/cand_target.npy")
    rowmask=np.repeat(early,n)
    ns=n[early]
    val={a:normalize(np.load(OUT/f"{a}-val.npy"),off,n) for a in arms}
    results={}
    for name,p in TRACKS.items():
        base=normalize(np.load(p.format("val")),off,n)
        best=(-np.inf,None,None)
        for arm,addition in val.items():
            for weight in WEIGHTS:
                s=(1-weight)*base[rowmask]+weight*addition[rowmask]
                score=float(ndcg_per_feed(s,labels[rowmask],np.cumsum(ns)-ns,ns).mean())
                if score>best[0]: best=score,arm,weight
        _,arm,weight=best
        selected=(1-weight)*base+weight*val[arm]
        by=ndcg_per_feed(selected,labels,off,n)
        ctrl=ndcg_per_feed(base,labels,off,n)
        info=dict(arm=arm,weight=weight,metrics={},source="preexisting checkpoint: "+p)
        for key,mask in {"all":np.ones(len(n),bool),"early":early,"late":late}.items():
            info["metrics"][key]=dict(ndcg=float(by[mask].mean()),delta=float((by[mask]-ctrl[mask]).mean()),feeds=int(mask.sum()))
        tf,tidx,tn=data("test")
        test=(1-weight)*normalize(np.load(p.format("test")),tidx,tn)+weight*normalize(np.load(OUT/f"{arm}-test.npy"),tidx,tn)
        assert np.isfinite(test).all()
        for split,scores in (("val",selected),("test",test)):
            np.save(OUT/f"{name}-{split}.npy",scores)
        items=np.load(FLAT/"test/cand_item_id.npy")
        keys=np.column_stack([np.repeat(tf["feed_id"].to_numpy(),tn),items])
        file=OUT/f"{name}-submission.parquet"
        serialize_submission(file,test,keys,TEMPLATE)
        with file.open("rb") as stream: info["sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
        results[name]=info
        print(name,info,flush=True)
    (Path(__file__).parent/"mixture.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arms",nargs="+")
    run(p.parse_args().arms)
