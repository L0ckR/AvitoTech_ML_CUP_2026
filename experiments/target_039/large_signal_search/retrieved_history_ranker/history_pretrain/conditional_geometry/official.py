"""Calibrate scores for disjoint label-blind edges and check both official releases and full NDCG."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from . import data, fit
from .. import evaluate as prior
from ..neighbor_choices import run as nearest
from ... import evaluate as ev, seed_pool, train
from ...grouped_adaptation import run
from ...transfer_audit.chronological import calibration_data
from ...v9_stream.complement16 import against_swa
from ...weight_average import after_fullft, evaluate as averages, forecast


GRID=(0.,1/16,1/8,1/4,1/2,1.)


def direct(split,keys,off):
    card=json.loads((data.HERE/"source-fit.json").read_text())
    if card["source_sha"]!=ev.sha(data.HERE/"source-data.json"):
        raise ValueError("Source data changed")
    path=data.WORK/f"{split}-edges.parquet"
    saved=json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
    train_sha=ev.sha(data.HERE/"source-fit.json")
    if path.exists() and saved.get("sha")==ev.sha(path) and saved.get("training")==train_sha:
        frame=pl.read_parquet(path)
    else:
        models={}
        for name in fit.ARMS:
            model=fit.Comparator(name!="ordinary")
            ckpt=data.WORK/f"{name}.pt"
            if ev.sha(ckpt)!=card["proofs"][name]["weights"]:
                raise ValueError("Source checkpoint changed")
            model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"),strict=True)
            models[name]=model.eval()
        f,i=(keys[k].to_numpy() for k in ev.KEY)
        first=f[off[:-1]]
        bank=train.vectors(split)
        frames=[]
        for part in train.parts(split):
            s=train.Shard(split,part)
            chunk,positions=[],[]
            native=np.searchsorted(first,s.feed)
            np.testing.assert_array_equal(first[native],s.feed)
            for j,fi in enumerate(native):
                rows,v,e=data.edges(s,j,bank)
                np.testing.assert_array_equal(s.iid[rows],i[off[fi]:off[fi+1]])
                if not len(e):
                    continue
                chunk.append(data.features(s,j,rows,v,e,bank))
                positions.append(e+off[fi])
            if chunk:
                feature={c:np.concatenate([r[c] for r in chunk]) for c in fit.FIELDS}
                a,b=np.concatenate(positions).T
                z={name:fit.predict(m,feature) for name,m in models.items()}
                frames.append(pl.DataFrame(dict(a=a.astype("i4"),b=b.astype("i4"),feed=f[a],item_a=i[a],item_b=i[b],**z)))
        frame=pl.concat(frames).sort("a")
        run.save_scores(frame,path)
        ev.write_report(path.with_suffix(".json"),dict(sha=ev.sha(path),training=train_sha,edges=len(frame),split=split))
    a,b=(frame[k].to_numpy() for k in ("a","b"))
    f,i=(keys[k].to_numpy() for k in ev.KEY)
    for observed,expected in ((frame["feed"].to_numpy(),f[a]),(f[a],f[b]),(frame["item_a"].to_numpy(),i[a]),(frame["item_b"].to_numpy(),i[b])):
        np.testing.assert_array_equal(observed,expected)
    if np.unique(np.r_[a,b]).size!=2*len(a) or not np.all(i[a]<i[b]):
        raise ValueError("Duplicate or misoriented candidate edge")
    return a,b,{k:frame[k].to_numpy() for k in fit.ARMS}


def apply(base,a,b,diff,margin,scale,weight):
    if not weight:
        return base
    mix=(1-weight)*diff+weight*margin*scale
    flip=diff*mix<0
    left,right=a[flip],b[flip]
    out=base.copy()
    out[left],out[right]=base[right],base[left]
    return out


def summary(new,base,y):
    return {k:v for k,v in ev.compare(new,base,y).items()
            if k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}


def evaluate():
    keys,off=seed_pool.canonical("val")
    a,b,logits=direct("val",keys,off)
    with np.load(ev.DATA) as pack:
        d=dict(pack)
    card,_=against_swa.issued()
    raw=after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    graph=averages.raw_model(raw,"mean","pool",off)
    kernel=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    bases={"kernel":kernel,"swa512":after_fullft.half(kernel,graph,off)}
    cal=np.repeat(d["cal"],np.diff(off))
    kc,yc,oc,parents=calibration_data()
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Wrong clean calibration keys")
    np.testing.assert_array_equal(d["y"][cal],yc)
    clean={"kernel":parents["chronological_refit"],"swa512":after_fullft.half(parents["chronological_refit"],graph[cal],oc)}
    judge=ev.official_scorer()
    canonical=json.loads((nearest.HERE/"validation.json").read_text())
    selections={}
    for name,base in bases.items():
        inner=base.copy();inner[cal]=clean[name]
        z=ev.standardized(inner,off);dz=z[a]-z[b];keep=cal[a]
        scale={m:float(np.sqrt(np.mean(dz[keep]**2))/np.sqrt(np.mean(logits[m][keep].astype("f8")**2))) for m in fit.ARMS}
        curve=[]
        for w in GRID:
            cand=apply(inner,a,b,dz,logits["conditional"],scale["conditional"],w)[cal]
            curve.append(ev.assess(cand,d["f"][cal],d["i"][cal],yc,judge)["summary"]["ndcg"])
        if name=="swa512":
            np.testing.assert_allclose(curve[0],.3744081237623924,atol=1e-12,rtol=0)
        selections[name]=dict(weight=GRID[int(np.argmax(curve))],scale=scale,ndcg=curve,grid=GRID)
    ev.write_report(data.HERE/"calibration.json",dict(selection=selections,source=ev.sha(data.HERE/"source-fit.json"),cal_feeds=len(oc)-1))
    waves={}
    for w in ("early","late"):
        keep=np.repeat(d[w],np.diff(off));edge=keep[a]
        p=edge&(d["y"][a]!=d["y"][b])
        known=canonical["waves"][w]
        if (int(edge.sum()),int(p.sum()))!=(known["pairs"],known["one_positive_pairs"]):
            raise ValueError("Mutual-nearest coverage differs from reference")
        f,i,y=(d[k][keep] for k in ("f","i","y"))
        compact,ctx=np.unique(d["f"][a[p]],return_inverse=True)
        def accuracy(logit):
            oriented=np.where(d["y"][a[p]]>0,logit[p],-logit[p])
            correct=(oriented>0)+.5*(oriented==0)
            return float((np.bincount(ctx,weights=correct)/np.bincount(ctx)).mean())
        perf={m:accuracy(logits[m]) for m in fit.ARMS}
        metrics={}
        for name,base in bases.items():
            meas=lambda values:ev.assess(values[keep],f,i,y,judge)
            ref=meas(base)
            z=ev.standardized(base,off);dz=z[a]-z[b]
            perf[name]=accuracy(dz)
            oracle=meas(apply(base,a,b,dz,d["y"][a].astype("f4")-d["y"][b],1.,1.))
            result={}
            sel=selections[name]
            for dose,wgt in (("selected",sel["weight"]),("fixed_quarter",.25)):
                scored={m:meas(apply(base,a,b,dz,logits[m],sel["scale"][m],wgt)) for m in fit.ARMS}
                cond=scored["conditional"]
                result[dose]=dict(weight=wgt, ndcg=cond["summary"]["ndcg"],ordinary=scored["ordinary"]["summary"]["ndcg"],
                    shuffled=scored["shuffled"]["summary"]["ndcg"], vs_parent=summary(cond,ref,y),
                    vs_ordinary=summary(cond,scored["ordinary"],y),vs_shuffled=summary(cond,scored["shuffled"],y))
            metrics[name]=dict(parent=ref["summary"]["ndcg"],oracle_delta=summary(oracle,ref,y)["delta"],**result)
            if name=="swa512":
                np.testing.assert_allclose(metrics[name]["parent"],card["waves"][w]["ndcg"]["mean"],rtol=0,atol=1e-12)
                np.testing.assert_allclose(metrics[name]["oracle_delta"],known["oracle"]["delta"],rtol=0,atol=1e-12)
        waves[w]=dict(feeds=int(d[w].sum()),edges=int(edge.sum()),discordant_edges=int(p.sum()),informative_feeds=len(compact),
                      pair_accuracy=perf,bases=metrics)
    passed={name:all(w["bases"][name]["selected"][c]["delta"]>0 for w in waves.values()
                     for c in ("vs_parent","vs_ordinary","vs_shuffled")) for name in bases}
    out=dict(waves=waves,eligible=passed,calibration=ev.sha(data.HERE/"calibration.json"),source=ev.sha(data.HERE/"source-fit.json"))
    ev.write_report(data.HERE/"official.json",out)
    print(json.dumps(out,indent=2),flush=True)
    return out


def release(report):
    allowed=[n for n,ok in report["eligible"].items() if ok]
    if not allowed:
        return
    keys,off=seed_pool.canonical("test")
    a,b,logits=direct("test",keys,off)
    old=json.loads((ev.kernel.HERE/"submission.json").read_text())
    _,swa_path=against_swa.issued()
    parents={"swa512":swa_path,"kernel":ev.kernel.HERE/old["file"]}
    if ev.sha(parents["kernel"])!=ev.PARENT_SHA:
        raise ValueError("Unexpected issued kernel")
    choice=json.loads((data.HERE/"calibration.json").read_text())["selection"]
    for name in allowed:
        base=ev.keyed_scores(parents[name],keys)
        z=ev.standardized(base,off)
        sel=choice[name]
        final=apply(base,a,b,z[a]-z[b],logits["conditional"],sel["scale"]["conditional"],sel["weight"])
        path=data.HERE/f"submission-conditional-geometry-{name}.parquet"
        with TemporaryDirectory(dir=data.HERE) as temp:
            staged=Path(temp)/"test.parquet"
            ev.write_submission(keys.with_columns(pl.Series("score",final)),ev.TEMPLATE,staged)
            frame=pl.read_parquet(staged);template=pl.read_parquet(ev.TEMPLATE)
            if frame.schema!=template.schema or not frame.select(ev.KEY).equals(template.select(ev.KEY)):
                raise ValueError("Wrong native submission schema or keys")
            np.testing.assert_array_equal(ev.keyed_scores(staged,keys).view("u4"),final.view("u4"))
            os.replace(staged,path)
        ev.write_report(data.HERE/f"release-{name}.json",dict(path=str(path),sha=ev.sha(path),feeds=len(off)-1,
            rows=len(keys),edges=len(a),parent_sha=ev.sha(parents[name]),test_logits_sha=ev.sha(data.WORK/"test-edges.parquet"),
            weight=sel["weight"],scale=sel["scale"]["conditional"],validation_sha=ev.sha(data.HERE/"official.json"),public=None))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    release(evaluate())
