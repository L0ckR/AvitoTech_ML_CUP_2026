"""Compare targeted retrieval to the actual released ensemble and the matched old-event control."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from . import forecast
from .. import evaluate as ev
from ..grouped_adaptation.swa_source import profiles
from ..history_pretrain.evaluate import paired
from ..transfer_audit import chronological
from ..v9_stream.complement16 import against_swa
from ..weight_average import after_fullft, evaluate as averages


def scales(scores,off):
    lengths=np.diff(off)
    values=scores.astype("f8")
    center=np.add.reduceat(values,off[:-1])/lengths
    std=np.sqrt(np.add.reduceat((values-np.repeat(center,lengths))**2,off[:-1])/lengths)
    return np.repeat(np.where(std>0,std,1.),lengths)


def features(split):
    keys,off,raw,_,_=profiles(split)
    path=forecast.WORK/f"{split}.parquet"
    info=json.loads((forecast.HERE/f"{split}-forecasts.json").read_text())
    if ev.sha(path)!=info["sha256"] or info["recipe"]["slot_code"]!=ev.sha(forecast.HERE/"slots.py"):
        raise ValueError("Raw retrieval interventions differ from their receipts")
    frame=pl.read_parquet(path)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Candidate coordinates differ")
    active=frame["n_slots"].to_numpy()>0
    eligible=frame["eligible"].to_numpy()
    if (active & ~eligible).any() or (frame["n_slots"].to_numpy()>4).any():
        raise ValueError("Routing support differs from the prescription")
    neural=averages.raw_model(raw,"mean","pool",off)
    denom={s:scales(raw[f"mean{s}"],off) for s in (42,666)}
    graph_sd=scales(neural,off)
    differences={}
    for arm in ("real","sham"):
        delta=np.zeros(len(frame),"f8")
        for s in (42,666):
            score=frame[f"{arm}{s}"].to_numpy()
            delta[active]+=(score[active].astype("f8")-raw[f"mean{s}"][active])/denom[s][active]
        differences[arm]=.25*delta/graph_sd
    return keys,off,neural,differences,active,eligible


def change(base, delta, weight):
    score=base.copy()
    support=(delta!=0)&(weight!=0)
    score[support]=(base[support].astype("f8")+weight*delta[support]).astype("f4")
    return score


def release(result):
    forecast.stage("test")
    keys,off,_,delta,active,_=features("test")
    _,incumbent=against_swa.issued()
    base=ev.keyed_scores(incumbent,keys)
    scores=change(base,delta["real"],result["weight"])
    np.testing.assert_array_equal(scores[~active].view("u4"),base[~active].view("u4"))
    out=forecast.HERE/"submission-swa512-distant-retrieval.parquet"
    with TemporaryDirectory(dir=forecast.HERE) as tmp:
        path=Path(tmp)/"submit.parquet"
        ev.write_submission(keys.with_columns(pl.Series("score",scores)),ev.TEMPLATE,path)
        template,stored=map(pl.read_parquet,(ev.TEMPLATE,path))
        if stored.schema!=template.schema or not template.select(ev.KEY).equals(stored.select(ev.KEY)):
            raise ValueError("Output differs from official template")
        np.testing.assert_array_equal(scores.view("u4"),ev.keyed_scores(path,keys).view("u4"))
        os.replace(path,out)
    ev.write_report(forecast.HERE/"submission.json",dict(path=str(out),sha256=ev.sha(out),rows=len(keys),
                    feeds=len(off)-1,reference=ev.sha(incumbent),validation_sha=ev.sha(forecast.HERE/"validation.json")))


def evaluate():
    keys,off,neural,delta,active,eligible=features("val")
    with np.load(ev.DATA) as archive:
        d=dict(archive)
    judge=ev.official_scorer()
    kc,yc,oc,parents=chronological.calibration_data()
    cal=np.repeat(d["cal"],np.diff(off))
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Calibration key mismatch")
    inner=after_fullft.half(parents["chronological_refit"],neural[cal],oc)
    grid=(0.,.5,1.)
    curve=[ev.assess(change(inner,delta["real"][cal],w),kc["feed_id"].to_numpy(),kc["item_id"].to_numpy(),yc,judge)["summary"]["ndcg"] for w in grid]
    np.testing.assert_allclose(curve[0],.3744081237623924,atol=1e-12,rtol=0)
    weight=grid[np.argmax(curve)]
    ev.write_report(forecast.HERE/"selection.json",dict(ndcg=curve,weight=weight,grid=grid,calibration_feeds=len(oc)-1,
                    val_forecast_receipt=ev.sha(forecast.HERE/"val-forecasts.json"),proxy=ev.sha(chronological.SCORES)))
    card,_=against_swa.issued()
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base=after_fullft.half(parent,neural,off)
    waves={}
    for w in ("early","late"):
        keep=np.repeat(d[w],np.diff(off))
        args=[d[k][keep] for k in ("f","i","y")]
        ref=ev.assess(base[keep],*args,judge)
        np.testing.assert_allclose(ref["summary"]["ndcg"],card["waves"][w]["ndcg"]["mean"],atol=1e-12,rtol=0)
        comparisons={}
        for name,coef in (("selected",weight),("full",1.)):
            real,sham=[ev.assess(change(base[keep],delta[k][keep],coef),*args,judge) for k in ("real","sham")]
            comparisons[name]=dict(ndcg=real["summary"]["ndcg"],sham=sham["summary"]["ndcg"],
                                   vs_swa=paired(real,ref,args[-1]),vs_control=paired(real,sham,args[-1]))
        waves[w]=dict(feeds=int(d[w].sum()),candidates=int(keep.sum()),eligible=int(eligible[keep].sum()),
                      changed_slots_candidates=int(active[keep].sum()),positives=int(d["y"][keep].sum()),
                      eligible_positives=int(d["y"][keep&eligible].sum()),changed_slots_positives=int(d["y"][keep&active].sum()),
                      swa512=ref["summary"]["ndcg"],**comparisons)
    ok=all(scores["selected"][arm]["delta"]>0 for scores in waves.values() for arm in ("vs_swa","vs_control"))
    result=dict(weight=weight,eligible=ok,waves=waves,selection_sha=ev.sha(forecast.HERE/"selection.json"),public=None)
    ev.write_report(forecast.HERE/"validation.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if ok:
        release(result)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate()
