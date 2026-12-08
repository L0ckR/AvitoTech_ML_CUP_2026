"""Frozen audience-kernel comparisons against the submitted two-period ranker."""
import argparse
import json

import numpy as np
import polars as pl

from ..sequential_transducer.context_readout.fit import make_baseline
from ..supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from .stage import HERE,WORK,QUERY


def axes(raw):
    d,s,sh=(raw[:,a:a+2].astype("f8") for a in (0,4,8))
    counts=[raw[:,a:a+2] for a in (2,6,10)]
    both=(counts[0]>=2)&(counts[1]>=2)
    common=both&(counts[2]>=2)
    x={"ratio":np.where(both,d-s,0),"common":np.where(common,d-s,0),
       "demand":np.where(common,d,0),"sham":np.where(common,d-sh,0),
       "shown":np.where(common,s,0)}
    return x,both,common


def write(name,data):
    (HERE/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def official():
    raw=np.load(WORK/"val.npy",mmap_mode="r")
    xs,both,common=axes(raw)
    d,b,old,prior=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    keys=pl.read_parquet(QUERY/"witness.parquet",columns=["feed_id","item_id"])
    np.testing.assert_array_equal(f,keys["feed_id"])
    np.testing.assert_array_equal(i,keys["item_id"])
    assert len(raw)==len(f) and len(np.unique(f[old]))==5006
    frozen={k:target_fit(x[old],b[old].astype("f8"),y[old],f[old]) for k,x in xs.items()}
    write("frozen",dict(weights={k:z.tolist() for k,z in frozen.items()},base_sha=prior["prior_sha256"]))
    waves={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer()
    def eval_score(scores,m):
        return assess(scores[m],f[m],i[m],y[m],judge)
    metrics={}
    selected={}
    for name,m in waves.items():
        fmask=f[m]; yy=y[m]
        refs={"base":eval_score(b,m)}
        for k,x in xs.items():
            refs[k]=eval_score((b.astype("f8")+x@frozen[k]).astype("f4"),m)
        refs["sham_same_weight"]=eval_score((b.astype("f8")+xs["sham"]@frozen["common"]).astype("f4"),m)
        pairs=[(k,"base") for k in xs]+[("common",k) for k in ("demand","sham","sham_same_weight")]
        comparisons={}
        for arm,base in pairs:
            comp=compare(refs[arm],refs[base],yy)
            comp["ndcg"]=float(refs[arm]["ndcg"].mean())
            comp["oracle_choose_new_only_when_better"]=float(np.maximum(0,refs[arm]["ndcg"]-refs[base]["ndcg"]).mean())
            comparisons[arm+"_vs_"+base]=comp
        if name=="calibration":selected={k:comparisons[k+"_vs_base"]["delta"]>0 for k in xs}
        pos=yy>0
        deep=pos&(refs["base"]["rank"]>30)
        metrics[name]=dict(feeds=len(np.unique(fmask)),candidates=len(yy),positives=int(pos.sum()),
                           full_ndcg_base=float(refs["base"]["ndcg"].mean()),comparisons=comparisons,
                           covered={k:dict(rows=int(mask.sum()),positives=int((mask&pos).sum()),
                                           deep_positives=int((mask&deep).sum()))
                                for k,mask in (("both_vector",both[m,0]),("both_events",both[m,1]),("common_events",common[m,1]))})
    write("results",dict(weights={k:z.tolist() for k,z in frozen.items()},selected=selected,waves=metrics))
    print({k:(v["comparisons"]["ratio_vs_base"]["delta"],v["comparisons"]["common_vs_sham"]["delta"])
           for k,v in metrics.items()},flush=True)


def source():
    tags=("late-same","late-diff","late-same-near","late-diff-near")
    out={}
    for tag in tags:
        raw=np.load(WORK/(tag+".npy"))
        xs,both,common=axes(raw)
        group={}
        for axis,which in enumerate(("user","state")):
            mask=common[:,axis].reshape(-1,2,2).all((1,2))
            values={}
            for k in ("common","sham","demand","shown"):
                s=xs[k][:,axis].reshape(-1,2,2)[mask]
                dif=s[:,:,0]-s[:,:,1]
                assignment=dif.sum(1)
                def acc(x):
                    return float(np.mean((x>0)+.5*(x==0))) if x.size else None
                values[k]=dict(assignment=acc(assignment),utility_pair=acc(dif))
            group[which]=dict(usable_assignments=int(mask.sum()),all_assignments=len(mask),scores=values)
        out[tag]=group
    write("source",out)
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["official","source"])
    opt=p.parse_args()
    {"official":official,"source":source}[opt.mode]()
