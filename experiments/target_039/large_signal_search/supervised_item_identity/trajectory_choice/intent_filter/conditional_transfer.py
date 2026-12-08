"""Calibrate how much changing only the order of a buyer's actions alters the public incumbent."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from .fit import HERE, ROOT, archive, target_fit
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, digest, official_scorer


def modifiers(base, f, history_size):
    st,n=components(f)
    gap=np.repeat(np.maximum.reduceat(base,st),n)-base
    return np.column_stack((np.ones(len(f)),np.tanh((1.5-gap)/1.5),
                            np.clip(np.repeat(np.log2(n/80),n),-3.,3.),
                            np.clip(np.log2((history_size+1)/65),-3.,1.)))


def interventions(scores):
    columns={c:scores[c].to_numpy().astype("f8") for c in scores.columns if c not in ("feed_id","item_id")}
    real=columns["real"]-columns["real_order_sham4"]
    sham=columns["sham_real_order"]-columns["sham_order_sham4"]
    placebo=columns["sham"]-columns["sham_order_sham4"]
    return {"true_order":real,"sham_trained":sham,"random_order":placebo,"difference":real-sham}


def run():
    d,b,old,meta=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    score_file=ROOT/"values-val.parquet"
    frame=pl.read_parquet(score_file)
    assert np.array_equal(frame["feed_id"],f) and np.array_equal(frame["item_id"],i)
    assert np.array_equal(f,archive("val","feed")) and np.array_equal(i,archive("val","item"))
    length=archive("val","hlen")[archive("val","ctx")].astype("i4")
    features=modifiers(b,f,length)
    judge=official_scorer()
    masks={"calibration":cal,"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    refs={k:assess(b[m],f[m],i[m],y[m],judge) for k,m in masks.items()}
    out={}; ws={}; predictions={}
    for arm,z in interventions(frame).items():
        x=z[:,None]*features
        w=target_fit(x[old],b[old].astype("f8"),y[old],f[old])
        ws[arm]=w.tolist()
        pred=(b.astype("f8")+x@w).astype("f4")
        out[arm]={}
        predictions[arm]={}
        for k,m in masks.items():
            a=assess(pred[m],f[m],i[m],y[m],judge)
            predictions[arm][k]=a
            r=refs[k]
            s=compare(a,r,y[m]); pos=y[m]>0
            s["top10_enter"]=int((pos&(a["rank"]<=10)&(r["rank"]>10)).sum())
            s["top10_exit"]=int((pos&(a["rank"]>10)&(r["rank"]<=10)).sum())
            out[arm][k]=s
        print(arm,{k:round(s["delta"],7) for k,s in out[arm].items()},flush=True)
    contrasts={arm:{k:compare(predictions["true_order"][k],predictions[arm][k],y[m])
                    for k,m in masks.items()} for arm in ("sham_trained","random_order")}
    (HERE/"conditional.json").write_text(json.dumps(dict(prediction_hash=digest(score_file),
        baseline_hash=meta["prior_sha256"],fitted_feeds=len(components(f[old])[0]),
        coefficients=ws,results=out,versus_controls=contrasts),indent=2,allow_nan=False)+"\n")


if __name__=="__main__": run()
