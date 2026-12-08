"""Conditional category demand from different decisions on the same two offered item IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl

from ..crossed_context.run import fit as nuisance_fit, accuracy
from ..crossed_context.stability.fit import solve
from ..model import save_json, digest
from ...sequential_transducer.data import Shard, parts

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-supervised-item-identity/crossed-categories")
STATE=WORK/"group-state"
TAGS=("early-all","early-near","late-all","late-near")
ARMS=("personal","sham","ordinary","supply")


def source(tag):
    with np.load(WORK/(tag+".npz")) as z:
        p=z["pos"].astype("f8"); n=z["size"]
        cos=z["cos"].astype("f8")
        cat=z["cat"]
        assert np.all(cat[:,0]!=cat[:,1]) and np.array_equal(cat[:,0],cat[:,3])
        assert np.array_equal(cat[:,1],cat[:,2]) and np.all(z["target"]==[1,0,1,0])
        assert np.array_equal(np.sign(p[:,0]-p[:,1]), np.sign(p[:,3]-p[:,2]))
        if tag.endswith("near"):
            assert np.max(np.abs(p[:,::2]-p[:,1::2]),initial=0)<=10
    d=np.asarray(np.load(STATE/(tag+".npy"),mmap_mode="r"),dtype="f8")
    assert d.ndim==3 and d.shape[:2]==p.shape and np.isfinite(d).all()
    nu=np.stack([np.log1p(p),1/np.log2(p+2),p/n,(p<3).astype("f8"),
                (p<10).astype("f8"),(p<30).astype("f8"),cos],axis=-1)
    return d[:,::2]-d[:,1::2],nu[:,::2]-nu[:,1::2]


def train(supply_indices):
    raw,nu=source("early-all"); X=raw.sum(1); off=nu.sum(1)
    C=np.load(STATE/"source-moment.npy")
    assert C.shape==(X.shape[1],X.shape[1]) and np.linalg.eigvalsh(C).min()>-1e-6
    k=(np.abs(X)>1e-6).sum(0)>=100
    supply=np.zeros(len(k),dtype=bool);supply[supply_indices]=True
    b0=nuisance_fit(off,0.,.025); anchor=off@b0
    flips=np.ones(len(X)); flips[np.random.default_rng(23987).permutation(len(X))[:len(X)//2]]=-1
    ordinary_nu=nu.reshape(-1,nu.shape[-1]);oa=nuisance_fit(ordinary_nu,0.,.025)
    weights=dict(personal=solve(X,anchor,k,C),sham=solve(X*flips[:,None],anchor,k,C),
                 ordinary=solve(raw.reshape(-1,len(k)),ordinary_nu@oa,k,C),
                 supply=solve(X,anchor,k&supply,C))
    np.savez(WORK/"weights.npz",**weights)
    result={}
    for tag in TAGS:
        d,nuis=source(tag); x=d.sum(1); offset=nuis.sum(1)
        cos=offset[:,-1]
        values=dict(cosine=cos,nuisance=offset@b0)
        for name,w in weights.items():
            values[name]=x@w
            values["cos_plus_"+name]=(oa if name=="ordinary" else b0)[-1]*cos+x@w
            values["nuisance_plus_"+name]=offset@(oa if name=="ordinary" else b0)+x@w
        result[tag]={key:accuracy(v) for key,v in values.items()}
    save_json(HERE/"source-results.json",dict(training_comparisons=len(X),active=np.flatnonzero(k).tolist(),
        supply_indices=list(map(int,supply_indices)),intercept_nuisance=b0.tolist(),ordinary_nuisance=oa.tolist(),
        model_sha256=digest(WORK/"weights.npz"),source_moment_sha256=digest(STATE/"source-moment.npy"),scores=result))
    print({tag:{n:round(z[n]["accuracy"],5) for n in ("cosine","cos_plus_personal","cos_plus_sham","cos_plus_supply")}
           for tag,z in result.items()},flush=True)


def export(split):
    with np.load(STATE/f"{split}.npz") as z:
        features=z["x"].astype("f8"); f=z["f"]; category=z["cat"]
    with np.load(WORK/"weights.npz") as ws:
        score=features@np.column_stack([ws[k] for k in ARMS])
    key=pl.DataFrame(dict(feed_id=f,category=category,**{arm:score[:,j].astype("f4") for j,arm in enumerate(ARMS)}))
    assert key.select(pl.struct("feed_id","category").n_unique()).item()==len(key)
    pieces=[]
    for k in parts(split):
        s=Shard(split,k)
        frame=pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,category=s.cat))
        pieces.append(frame)
    pred=pl.concat(pieces).join(key,on=["feed_id","category"],how="left",validate="m:1").drop("category").sort("feed_id","item_id")
    assert all(pred[x].null_count()==0 and pred[x].is_finite().all() for x in ARMS)
    file=WORK/f"values-{split}.parquet"; tmp=file.with_suffix(".partial")
    pred.write_parquet(tmp); tmp.replace(file)
    print(split,len(pred),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("train","export"))
    parser.add_argument("--supply-indices",type=int,nargs="+")
    parser.add_argument("--split",choices=("val","test"),default="val")
    a=parser.parse_args()
    if a.action=="train":
        if a.supply_indices is None: parser.error("Supply-only indices in the field manifest are required")
        train(a.supply_indices)
    else: export(a.split)
