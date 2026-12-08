"""Collect keyed score families. Missing historical held-only values are explicitly null."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK=Path("/tmp/avito-model-agreement")
DATA=Path("/tmp/avito-metric-policy/data.npz")
TREE=Path("/tmp/avito-cross-source-stack")
PROD=Path("/tmp/avito-fulltrain/results/train-r02")
OOF=Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
SID=Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
CHOICE=Path("/tmp/avito-choice-expert")
KEY=["feed_id","item_id"]
PUB=HERE.parent/"exact_covisits/recent/submission-choice-covisits-two-periods.parquet"
MODELS=("r02","sid_release","r02_source","catboost","hstu","choice","graph","sid_warm")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path,key,cols):
    t=pl.read_parquet(path,columns=[*KEY,*cols]).sort(KEY)
    assert t.select(KEY).cast(key.schema).equals(key),path
    return [t[k].to_numpy() for k in cols]


def rank(f,i,v):
    order=np.lexsort((i,-v,f))
    st=np.r_[0,np.where(np.diff(f))[0]+1]
    n=np.diff(np.r_[st,len(f)])
    r=np.empty(len(f),"i4")
    r[order]=np.repeat(st+n,n)-np.arange(len(f))
    return r


def make(split):
    hist = split=="val"
    if hist:
        d=np.load(DATA)
        f,i,b=d['f'],d['i'],d['b']
        old=d['t']<=1790110848
        k=pl.DataFrame({"feed_id":f,"item_id":i})
    else:
        q=pl.read_parquet(PUB).sort(KEY)
        k=q.select(KEY); f,i,b=[q[c].to_numpy() for c in [*KEY,"score"]]
    out={"public":b}
    scores=[]
    for seed in (42,666,2026):
        if hist:
            x=np.empty(len(f),"f4")
            for mask,path in [(old,OOF/f"oof_nn_seed-{seed}.parquet"),(~old,PROD/f"seed-{seed}/validation_predictions.parquet")]:
                x[mask]=read(path,k.filter(mask),["score"])[0]
        else:
            x=read(PROD/f"seed-{seed}/submission.parquet",k,["score"])[0]
        scores.append(rank(f,i,x))
    raw=sum(scores)
    out["r02"]=rank(f,i,raw)
    if hist:
        keep=~old
        base=ROOT/"solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
        assert np.array_equal(out["r02"][keep],read(base,k.filter(keep),["score"])[0])
        mixed=2*raw[keep]
        for seed in (42,666):
            x=read(SID/f"seed-{seed}/validation_predictions.parquet",k.filter(keep),["score"])[0]
            mixed+=rank(f[keep],i[keep],x)
        release=np.full(len(f),np.nan,"f4")
        release[keep]=rank(f[keep],i[keep],mixed)
        out["sid_release"]=release
        z=read(TREE/"strong-val.parquet",k,["r02_source","catboost_source","hstu_source"])
        out.update(zip(("r02_source","catboost","hstu"),z))
        a,b=read(CHOICE/"validation-predictions-equal-42-666.parquet",k,["direct","intrinsic"])
    else:
        for tag,p in [("r02",ROOT/"solution/history-neural-fulltrain-r02/submission-ensemble.parquet"),("sid_release",ROOT/"solution/sid-next-item-20261118/submission-sid-next-r02.parquet")]:
            x=read(p,k,["score"])[0]
            if tag in out:np.testing.assert_array_equal(x,out[tag])
            out[tag]=x
        a,b=np.mean([read(CHOICE/f"test-predictions-{s}.parquet",k,["direct","intrinsic"]) for s in (42,666)],axis=0,dtype="f8")
        for tag in ("r02_source","catboost","hstu"):
            p=WORK/f"{tag}-test.parquet"
            if p.exists():out[tag]=read(p,k,[tag])[0]
    out["choice"]=a.astype("f8")-b
    old=Path("/tmp/avito-exact-validation-replay") if hist else Path("/tmp/avito-exact-test")
    old=read(old/"witness.parquet",k,["any_witness"])[0]
    new=read(Path("/tmp/avito-recent-witness")/split/"witness.parquet",k,["recent"])[0]
    # A categorical order fixed without looking at any official label:
    # both > old only > recent only > neither (actual released coefficient ordering).
    out["graph"]=2*old.astype("i1")+new
    warm=WORK/f"sid-warm-{split}.parquet"
    if warm.exists():out["sid_warm"]=read(warm,k,["sid_warm"])[0]
    result=k.with_columns(*[pl.Series(m,v).cast(pl.Float32).fill_nan(None) for m,v in out.items()])
    dst=WORK/f"{split}.parquet"
    result.write_parquet(dst)
    note={"rows":len(f),"feeds":int(k["feed_id"].n_unique()),"sha256":sha(dst),
          "columns":{c:len(result)-result[c].null_count() for c in result.columns},
          "canonical_sample":k.head(1).to_dicts()+k.tail(1).to_dicts()}
    (HERE/f"{split}-library.json").write_text(json.dumps(note,indent=2)+"\n")
    print(note,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("val","test"))
    make(p.parse_args().split)
