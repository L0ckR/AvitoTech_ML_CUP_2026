"""Attribute the already declared 1/16 run; no model selection or new predictions."""
import json

import numpy as np

from . import data, official
from ... import evaluate as ev, seed_pool
from ...v9_stream.complement16 import against_swa
from ...weight_average import after_fullft, evaluate as average, forecast


def analysed():
    established=json.loads((data.HERE/"official.json").read_text())
    keys,off=seed_pool.canonical("val")
    with np.load(ev.DATA) as archive:
        d=dict(archive)
    card,_=against_swa.issued()
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    kernel=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(kernel,average.raw_model(raw,"mean","pool",off),off)
    model=ev.keyed_scores(data.WORK/"val-real.parquet",keys)
    cat=official.categories(keys)
    chosen=official.permuted(base,model,off,d["f"],d["i"],cat,1/16)
    widths=np.diff(off)
    feed_index=np.repeat(np.arange(len(widths)),widths)
    at=np.arange(len(keys))-np.repeat(off[:-1],widths)
    disc=1/np.log2(np.arange(max(widths))+2)
    ideal=np.r_[0,np.cumsum(disc)][np.add.reduceat(d["y"].astype("i8"),off[:-1])]
    scale=np.maximum(ideal,1)
    positions=[]
    for z in (base,chosen):
        ordered=np.lexsort((d["i"],d["y"],-z,d["f"]))
        pos=np.empty_like(ordered)
        pos[ordered]=at
        positions.append(pos)
    before,after=positions
    bands={"1":(0,1),"2-5":(1,5),"6-10":(5,10),"11+":(10,max(widths))}
    rows={}
    matches=official.collect_pairs(d)
    for wave,(p,n,slates) in matches.items():
        mask=np.repeat(d[wave],widths)
        used=(d["y"]>0)&mask
        yfeed=feed_index[used]
        old,new=before[used],after[used]
        contributions={}
        for k,(lo,hi) in bands.items():
            gain=disc[new]*((new>=lo)&(new<hi))-disc[old]*((old>=lo)&(old<hi))
            contributions[k]=float((gain/scale[yfeed]).sum()/d[wave].sum())
        delta=sum(contributions.values())
        np.testing.assert_allclose(delta,established["waves"][wave]["fixed_1_16"]["vs_swa"]["delta"],atol=1e-12,rtol=0)
        # Uniformly choose one eligible positive->nearest negative pair per menu.
        # These pair-swap opportunities overlap across positives, so average within feed.
        w=np.abs(disc[before[p]]-disc[before[n]])/scale[slates]
        correct=(model[p]>model[n])+.5*(model[p]==model[n])
        baseline=(before[p]<before[n]).astype(float)
        _,idx=np.unique(slates,return_inverse=True)
        w=w/np.bincount(idx)[idx]
        rows[wave]=dict(exact_delta_by_position=contributions, verified_sum=delta,
            nearest_pairs=len(p), nearest_feeds=int(idx.max()+1),
            impact_weighted_pair_acc=dict(model=float(np.average(correct,weights=w)),
                                          swa512=float(np.average(baseline,weights=w))),
            closest_pair_oriented_swap_delta_per_covered_feed=float(np.sum(w*(correct-baseline))/(idx.max()+1)))
    out=dict(source=ev.sha(data.HERE/"official.json"),diagnostic_only=True,rows=rows)
    ev.write_report(data.HERE/"rank-impact.json",out)
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    analysed()
