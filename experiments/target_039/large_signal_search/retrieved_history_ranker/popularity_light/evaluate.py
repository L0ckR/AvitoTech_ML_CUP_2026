"""Compare two trained source views on the same complete validation and held chronology."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from . import arm, forecast
from .. import evaluate as ev, seed_pool
from ..v9_stream.complement16 import against_swa
from ..weight_average import after_fullft, collect, evaluate as averages

WEIGHT=.20


def z_mix(base,v,off):
    return ev.mixture(base,v,ev.standardized(base,off),ev.standardized(v,off),WEIGHT)


def scores(folder,step,split,keys):
    p=folder/f"{step}-{split}.parquet"
    note=json.loads(p.with_suffix(".json").read_text())
    if (note["pred_sha"]!=ev.sha(p) or note["ckpt_sha"]!=ev.sha(folder/f"{step}.pt")
            or note["split"]!=split or note["rows"]!=len(keys)):
        raise ValueError("Wrong trained model or source candidate set")
    return ev.keyed_scores(p,keys),note


def assess(device,step):
    if ev.sha(ev.DATA)!=ev.DATA_SHA:
        raise ValueError("Changed raw labels or validation masks")
    with np.load(ev.DATA) as src: d=dict(src)
    ev.validate_groups(d)
    keys,off=seed_pool.canonical("val")
    np.testing.assert_array_equal(keys.to_numpy(),np.column_stack((d["f"],d["i"])))
    light,lproof=scores(arm.folder(device),step,"val",keys)
    full,fproof=scores(arm.control(device),step,"val",keys)
    card,_=against_swa.issued()
    ref=after_fullft.read_forecasts(collect.WORK/"512-val.parquet",keys,card["validation_sha"])
    kernel=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    incumbent=after_fullft.half(kernel,averages.raw_model(ref,"mean","pool",off),off)
    models=dict(full=full,light=light,swa512=incumbent,
                plus_full=z_mix(incumbent,full,off),plus_light=z_mix(incumbent,light,off))
    judge=ev.official_scorer()
    whole={k:ev.assess(v,d["f"],d["i"],d["y"],judge)["summary"]["ndcg"] for k,v in (("full",full),("light",light))}
    archived=json.loads((arm.control(device)/f"{step}-comparison.json").read_text())
    if archived["v9"]!=fproof:
        raise ValueError("Original matched-control evaluation used another forecast")
    np.testing.assert_allclose(whole["full"],archived["waves"]["all"]["native_v9"],rtol=0,atol=1e-12)
    waves={}
    for name in ("cal","early","late"):
        mask=np.repeat(d[name],np.diff(off))
        f,i,y=(d[c][mask] for c in ("f","i","y"))
        rows={k:ev.assess(v[mask],f,i,y,judge) for k,v in models.items()}
        nd={k:v["summary"]["ndcg"] for k,v in rows.items()}
        np.testing.assert_allclose(nd["full"],archived["waves"][name]["native_v9"],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd["swa512"],card["waves"][name]["ndcg"]["mean"],rtol=0,atol=1e-12)
        diffs={}
        for a,b in (("light","full"),("plus_light","swa512"),("plus_light","plus_full")):
            detail=ev.compare(rows[a],rows[b],y)
            diffs[a+"-vs-"+b]={k:detail[k] for k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}
        waves[name]=dict(feeds=int(d[name].sum()),candidates=int(mask.sum()),ndcg=nd,paired=diffs)
    eligible=device=="cuda" and step==128 and all(waves[w]["paired"][arm_name]["delta"]>0
                  for arm_name in ("plus_light-vs-swa512","plus_light-vs-plus_full") for w in ("early","late"))
    result=dict(device=device,step=step,weight=WEIGHT,control=arm.control(device).name,issued_sha=against_swa.ISSUED,
                full_inputs=fproof,light_inputs=lproof,validation_sha=ev.DATA_SHA,source_only_official_all_14423=whole,
                waves=waves,eligible=eligible,public=None)
    ev.write_report(arm.HERE/f"comparison-{device}-{step}.json",result)
    print(device,step,whole,{w:waves[w]["paired"] for w in ("early","late")},flush=True)
    return result


def release(result):
    if not result["eligible"] or result["weight"]!=WEIGHT:
        raise ValueError("Prior validation gate did not pass")
    keys,off=seed_pool.canonical("test")
    _,parent=against_swa.issued()
    base=ev.keyed_scores(parent,keys)
    light,info=scores(arm.folder("cuda"),128,"test",keys)
    if info["ckpt_sha"]!=result["light_inputs"]["ckpt_sha"]:
        raise ValueError("Test model differs from validation")
    values=z_mix(base,light,off)
    dest=arm.HERE/"submission-swa512-popularity-light-128.parquet"
    with TemporaryDirectory(dir=arm.HERE) as folder:
        p=Path(folder)/"release.parquet"
        ev.write_submission(keys.with_columns(pl.Series("score",values)),ev.TEMPLATE,p)
        pred=pl.read_parquet(p); sample=pl.read_parquet(ev.TEMPLATE)
        if (pred.schema!=sample.schema or len(pred)!=2904806 or len(off)-1!=28595
                or not pred.select(ev.KEY).equals(sample.select(ev.KEY)) or pred.select(ev.KEY).is_duplicated().any()
                or not np.array_equal(ev.keyed_scores(p,keys).view("u4"),values.view("u4"))):
            raise ValueError("Test template or score mismatch")
        if dest.exists() and ev.sha(p)!=ev.sha(dest): raise ValueError("Release changed")
        if not dest.exists(): os.link(p,dest)
    ev.write_report(arm.HERE/"release.json",dict(path=str(dest),sha256=ev.sha(dest),rows=len(keys),feeds=len(off)-1,
                    checkpoint_sha=info["ckpt_sha"],source_forecast_sha=info["pred_sha"],reference_sha=ev.sha(parent),
                    template_sha=ev.sha(ev.TEMPLATE),validation_sha=ev.sha(arm.HERE/"comparison-cuda-128.json"),
                    all_scores_verified=True,public=None))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu","cuda"), required=True)
    cli.add_argument("--step", type=int, required=True)
    args=cli.parse_args()
    assess(args.device,args.step)
