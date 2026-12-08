"""Evaluate fine-tuning initialized at the issued SWA weights, over the complete original slates."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from . import evaluate as ft, folds, run
from .. import evaluate as ev, seed_pool
from ..weight_average import after_fullft as ref, collect, evaluate as study, forecast


def profiles(split):
    path = forecast.forecast_path(split,512)
    scores = json.loads((collect.HERE/"progress-512.json").read_text())
    receipt = json.loads((collect.HERE/"mean512-test-verified.json").read_text())
    if (ev.sha(path)!=receipt["files_sha256"][split] or
            scores["release"]["sha256"]!=receipt["files_sha256"]["submission"]):
        raise ValueError("The reference forecasts differ from the actual SWA release")
    keys,off = seed_pool.canonical(split)
    table = pl.read_parquet(path)
    if not table.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Reference covers another set of candidates")
    return keys,off,{k:table[k].to_numpy() for k in ("mean42","mean666")},scores,receipt


def adapted(split, keys, off, raw, receipt):
    tuned,proof = ft.pooled(split,keys,"temporal",512,"mean")
    for seed in (42,666):
        root = run.work_for(512,"mean") / "temporal"
        v = json.loads((root/f"{seed}-{split}.json").read_text())
        if (v["source"]!=receipt["checkpoint_lineages"][str(seed)]["bundle_sha"] or
                v["fit_feeds"]!=7533 or v["optimizer_steps"]!=468 or v["fold"]!=-1 or
                v["prediction_inputs_sha"]!=ev.sha(run.HERE/f"inputs-{split}.json")):
            raise ValueError("A different fit, feature table or source entered the ensemble")
    source = study.raw_model(raw,"mean","pool",off)
    post = ref.half(tuned[42],tuned[666],off)
    return source,ref.half(source,post,off),proof


def validate():
    keys,off,raw,card,receipt = profiles("val")
    with np.load(ev.DATA) as pack:
        data = dict(pack)
    kernel = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    ext = data["early"] | data["late"]
    rows = np.repeat(ext,np.diff(off))
    sizes = np.diff(off)[ext]
    suboff = np.r_[0,sizes.cumsum()]
    src,plus,proof = adapted("val",keys.filter(pl.Series(rows)),suboff,{k:a[rows] for k,a in raw.items()},receipt)
    current,candidate = [ref.half(kernel[rows],x,suboff) for x in (src,plus)]
    judge = ev.official_scorer()
    waves = {}
    for w in ("early","late"):
        m=np.repeat(data[w][ext],sizes)
        args=[data[k][rows][m] for k in ("f","i","y")]
        old,new = [ev.assess(x[m],*args,judge) for x in (current,candidate)]
        np.testing.assert_allclose(old["summary"]["ndcg"],card["waves"][w]["ndcg"]["mean"],atol=1e-12,rtol=0)
        waves[w]=dict(issued=old["summary"]["ndcg"],candidate=new["summary"]["ndcg"],**ev.compare(new,old,args[-1]))
    result=dict(waves=waves,origin="mean of 481..512 before fine-tuning",reference_sha=card["release"]["sha256"],
                proof=proof,eligible=all(r["delta"]>0 for r in waves.values()),public=None)
    ev.write_report(run.HERE/"swa512-finetune-validation.json",result)
    return result


def series():
    for split in ("val","test"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(folds.command,"run","--stage",512,"--origin","mean","--seed",s,
                              "--threads",2,"--split",split) for s in (42,666)]
            for job in jobs:
                job.result()
        result = validate()
        print("SWA-initialized fine-tune",split,{k:r["delta"] for k,r in result["waves"].items()},flush=True)
        if not result["eligible"]:
            break
        if split=="test":
            keys,off,raw,_,receipt=profiles(split)
            _,plus,proof=adapted(split,keys,off,raw,receipt)
            intermediate=run.work_for(512,"mean")/"temporal-test-neural.parquet"
            run.save_scores(keys.with_columns(pl.Series("score",plus)),intermediate)
            release=ev.build_test(intermediate,run.HERE/"submission-swa512-fullft-temporal.parquet",.5)
            ev.write_report(run.HERE/"swa512-finetune-test.json",dict(**release,proof=proof,
                            validation_sha=ev.sha(run.HERE/"swa512-finetune-validation.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-origin",action="store_true")
    if p.parse_args().check_origin:
        keys,_,_,_,receipt=profiles("val")
        for s in (42,666):
            _,digest=run.source(s,512,"mean")
            assert digest==receipt["checkpoint_lineages"][str(s)]["bundle_sha"]
        print("Validated both issued SWA origins on",len(keys),"candidate keys",flush=True)
    else:
        series()
