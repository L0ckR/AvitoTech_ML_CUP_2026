"""Estimate click probability conditional on logged slot, then integrate over random displays."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from .fit import FLAT, OUT, matrix, prepare_x

EXTRA=["slot_log", "slot_frac", "distance_log", "listed_to_observed", "at_short_truncation", "at_long_truncation"]
GRID=(0, .08, .28, .57, .86, 1)
ROUNDS=(90,210,380)


def positional(pos, end, size):
    dist=end-pos
    return np.column_stack((np.log1p(pos),pos/np.maximum(end,1),np.log1p(np.maximum(0,dist)),
                            (end+1)/size,((end<30)&(dist==2)),((end>=30)&(dist==0)))).astype("f4")


def fit():
    x,info,r=matrix("train")
    sel=r["adapted"]; sizes=np.diff(r["starts"]);mask=np.repeat(sel,sizes)
    n=sizes[sel];pos=r["positions"][mask]; group=np.repeat(np.arange(len(n)),n); off=np.cumsum(n)-n
    end=np.maximum.reduceat(pos,off)
    x=prepare_x(x,info,mask)
    xx=np.column_stack([x,positional(pos,end[group],n[group])]); del x
    y=r["labels"][mask]; k=np.add.reduceat(y,off,dtype="i4")
    # Each query's contribution is scaled by the ideal DCG of its positives.
    discount=np.r_[0,np.cumsum(1/np.log2(2+np.arange(int(k.max()))))]
    wt=(1/np.maximum(discount[k],1))[group]
    ds=lgb.Dataset(xx,label=y,weight=wt,feature_name=info["features"]+EXTRA)
    params=dict(objective="binary",num_threads=4,force_col_wise=True,learning_rate=.07,num_leaves=45,
                min_data_in_leaf=140,lambda_l2=5,max_bin=95,feature_fraction=.95,
                deterministic=True,seed=4837,verbosity=-1)
    model=lgb.train(params,ds,num_boost_round=max(ROUNDS))
    model.save_model(OUT/"marginal.lgb")
    return model


def score(model,x,n,rounds):
    """Integrate two boundary positions exactly and approximate the interior with six ordinal bins."""
    g=np.repeat(np.arange(len(n)),n)
    end=n-1
    # Slot M-3 and M-1 are kept separately because of training-time list truncation.
    cuts=[]
    for size in n:
        pos=np.arange(size)
        terminal=[int(size-3),int(size-1)]
        interior=np.setdiff1d(pos,terminal)
        chunks=np.array_split(interior,len(GRID))
        cuts.append([*[(int(v[len(v)//2]),len(v)/size) if len(v) else (0,0.) for v in chunks],
                     *[(v,1/size) for v in terminal]])
    cuts=np.asarray(cuts)
    extra=np.empty((len(x),x.shape[1]+len(EXTRA)),"f4")
    extra[:,:x.shape[1]]=x
    mean=np.zeros(len(x),"f8"); interior=np.zeros_like(mean); logits=np.zeros_like(mean)
    for k in range(cuts.shape[1]):
        p=cuts[:,k,0].astype("i4"); w=cuts[:,k,1]
        extra[:,x.shape[1]:]=positional(p[g],end[g],n[g])
        pred=model.predict(extra,num_iteration=rounds,num_threads=4,raw_score=True)
        mu=1/(1+np.exp(-pred))
        mean+=w[g]*mu; logits+=w[g]*pred
        if k<len(GRID):
            interior+=mu*(w/(1-2/n))[g]
    return {"marginal_ctr":mean.astype("f4"),"mean_logit":logits.astype("f4"),"nonterminal_ctr":interior.astype("f4")}


def main():
    file=OUT/"marginal.lgb"; model=lgb.Booster(model_file=str(file)) if file.exists() else fit()
    x,info,r=matrix("val")
    f=pl.read_parquet(FLAT/"val/feeds.parquet",columns=["timestamp"])
    ts=f["timestamp"].to_numpy()
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    n=np.diff(r["starts"]); selected=np.repeat(early,n);nn=n[early]
    xx=prepare_x(x,info,selected)
    trials={}
    for t in ROUNDS:
        for mode,p in score(model,xx,nn,t).items():
            trials[t,mode]=float(ndcg_per_feed(p,r["labels"][selected],np.cumsum(nn)-nn,nn).mean())
    t,mode=max(trials,key=trials.get)
    print("chosen",t,mode,trials[t,mode],flush=True)
    stats=dict(selected=dict(rounds=t,mode=mode),early_grid={str(k):v for k,v in trials.items()})
    for s in ("val","test"):
        x,info,r=matrix(s);n=np.diff(r["starts"])
        # Contiguous chunks of whole feeds avoid allocating eight test copies.
        out=np.empty(int(n.sum()),"f4")
        for a in range(0,len(n),650):
            b=min(a+650,len(n)); sl=slice(r["starts"][a],r["starts"][b])
            out[sl]=score(model,prepare_x(x[sl],info),n[a:b],t)[mode]
        assert np.isfinite(out).all()
        np.save(OUT/f"marginal-{s}.npy",out)
        if s=="val":
            by=ndcg_per_feed(out,r["labels"],r["starts"][:-1],n)
            stats["metrics"]=dict(all=float(by.mean()),early=float(by[early].mean()),late=float(by[late].mean()))
            print("metric",stats["metrics"],flush=True)
    (Path(__file__).parent/"marginal.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
