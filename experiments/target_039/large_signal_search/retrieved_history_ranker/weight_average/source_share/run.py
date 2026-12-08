"""Calibrate the old-model share as the two genuine graph trajectories gain experience."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from ... import evaluate as ev, seed_pool
from ...history_pretrain.evaluate import paired
from ...transfer_audit import chronological
from ...v9_stream.complement16 import against_swa
from .. import after_fullft as ref, collect, evaluate as weights, forecast


HERE=Path(__file__).resolve().parent
STAGES=(512,1024,2048,3072,4096,5120)
GRID=(.5,.25,.75,0.,1.)


def mix(base,neural,offset,share):
    return ev.mixture(base,neural,ev.standardized(base,offset),ev.standardized(neural,offset),share)


def calibrated(end,release):
    keys,off=seed_pool.canonical("val")
    with np.load(ev.DATA) as cached:
        d=dict(cached)
    card,issued=against_swa.issued()
    archive=forecast.forecast_path("val",end)
    receipt=json.loads(archive.with_suffix(".json").read_text())
    if receipt["config"]["window_end"]!=end:
        raise ValueError("Different graph stage")
    raw=ref.read_forecasts(archive,keys,receipt["sha256"])
    neural=weights.raw_model(raw,"mean","pool",off)
    kc,yc,oc,parents=chronological.calibration_data()
    cal=np.repeat(d["cal"],np.diff(off))
    if not keys.filter(pl.Series(cal)).cast(kc.schema).equals(kc):
        raise ValueError("Different calibration source")
    judge=ev.official_scorer()
    values=[]
    for w in GRID:
        scores=mix(parents["chronological_refit"],neural[cal],oc,w)
        values.append(ev.assess(scores,*[kc[k].to_numpy() for k in ev.KEY],yc,judge)["summary"]["ndcg"])
    if end==512:
        np.testing.assert_allclose(values[0],.3744081237623924,atol=1e-12,rtol=0)
    share=GRID[np.argmax(values)]
    selection=dict(stage=end,share=share,grid=list(GRID),curve=values,forecast=receipt["sha256"],
                   cal_proxy=ev.sha(chronological.SCORES),protocol=ev.sha(HERE/"protocol.md"))
    selection_path=HERE/f"selection-{end}.json"
    if selection_path.exists() and json.loads(selection_path.read_text())!=selection:
        raise ValueError("Selection provenance changed")
    ev.write_report(selection_path,selection)
    base=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    old_raw=ref.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    reference=ref.half(base,weights.raw_model(old_raw,"mean","pool",off),off)
    scores=[reference,mix(base,neural,off,.5),mix(base,neural,off,share)]
    waves={}
    for name in ("early","late"):
        keep=np.repeat(d[name],np.diff(off))
        args=[d[k][keep] for k in ("f","i","y")]
        old,fixed,chosen=[ev.assess(x[keep],*args,judge) for x in scores]
        np.testing.assert_allclose(old["summary"]["ndcg"],card["waves"][name]["ndcg"]["mean"],atol=1e-12,rtol=0)
        waves[name]=dict(feeds=int(d[name].sum()),swa512=old["summary"]["ndcg"],fixed=fixed["summary"]["ndcg"],
                         selected=chosen["summary"]["ndcg"],vs_swa512=paired(chosen,old,args[-1]),
                         vs_half=paired(chosen,fixed,args[-1]))
    ok=all(v["vs_swa512"]["delta"]>0 and (share==.5 or v["vs_half"]["delta"]>0) for v in waves.values())
    result=dict(waves=waves,eligible=ok,weight=share,selection_sha=ev.sha(selection_path),public=None)
    ev.write_report(HERE/f"validation-{end}.json",result)
    print("graph share",end,share,{w:v["vs_swa512"]["delta"] for w,v in waves.items()},flush=True)
    if ok and release:
        test_keys,test_off,cols,test_sha=weights.load_forecasts("test",end,"pool")
        raw=weights.raw_model(cols,"mean","pool",test_off)
        payload=collect.WORK/f"source-share-{end}-test.parquet"
        test_keys.with_columns(pl.Series("score",raw)).write_parquet(payload)
        standard=json.loads((collect.HERE/f"progress-{end}.json").read_text())
        existing=standard.get("release")
        if share==.5 and standard["selected"]=="mean" and existing:
            if existing["model_sha256"]!=ev.sha(payload):
                supplied=ev.keyed_scores(payload,test_keys)
                archived=ev.keyed_scores(collect.WORK/f"window-mean-pool-{end}-test.parquet",test_keys)
                np.testing.assert_array_equal(supplied.view("u4"),archived.view("u4"))
            output=existing
        else:
            output=ev.build_test(payload,HERE/f"submission-swa{end}-share-{int(share*100)}.parquet",share)
        ev.write_report(HERE/f"submission-{end}.json",dict(**output,graph_share=share,graph_test_sha=test_sha,public=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",type=int,choices=STAGES,default=512)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--release",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    for stage in (STAGES if args.watch else [args.stage]):
        if args.watch:
            while not (collect.HERE/f"progress-{stage}.json").exists():
                time.sleep(45)
        calibrated(stage,args.release)
