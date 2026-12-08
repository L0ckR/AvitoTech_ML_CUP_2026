"""Apply the predeclared 1/8 native v9 mixture to the released first-epoch SWA ranker."""
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from . import check
from ... import evaluate as ev, seed_pool
from ...weight_average import after_fullft, collect, evaluate as averages, forecast


ISSUED = "cba3ea669166abdb8fd8b4c226e96dd83cfe4ebbbb791c9058bc023f31a570f8"


def source(step, split, keys):
    path = check.RUN/f"{step}-{split}.parquet"
    record = json.loads(path.with_suffix(".json").read_text())
    if (record["split"] != split or ev.sha(path) != record["pred_sha"] or
            ev.sha(check.RUN/f"{step}.pt") != record["ckpt_sha"] or record["rows"]!=len(keys)):
        raise ValueError("Native forecasts are incomplete or have changed")
    return ev.keyed_scores(path,keys), record


def issued():
    card = json.loads((collect.HERE/"progress-512.json").read_text())
    path = Path(card["release"]["path"])
    verified = json.loads((collect.HERE/"mean512-test-verified.json").read_text())
    if ev.sha(path)!=ISSUED or verified["files_sha256"]["submission"]!=ISSUED or card["release"]["sha256"]!=ISSUED:
        raise ValueError("The previously released reference changed")
    return card, path


def mix(old, new, offsets):
    return ev.mixture(old,new,ev.standardized(old,offsets),ev.standardized(new,offsets),check.WEIGHT)


def validate(step):
    card, _ = issued()
    keys,off = seed_pool.canonical("val")
    native, info = source(step,"val",keys)
    with np.load(ev.DATA) as pack:
        data = dict(pack)
    raw = after_fullft.read_forecasts(forecast.forecast_path("val",512),keys,card["validation_sha"])
    old_kernel = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    base = after_fullft.half(old_kernel,averages.raw_model(raw,"mean","pool",off),off)
    rng = np.random.default_rng(check.SEED)
    shuffled = native.copy()
    digest = sha256()
    for lo,hi in zip(off[:-1],off[1:],strict=True):
        perm = rng.permutation(hi-lo)
        digest.update(perm.astype("<i4").tobytes())
        shuffled[lo:hi] = native[lo+perm]
    if digest.hexdigest()!=check.PERMUTATION_SHA:
        raise ValueError("The v9 negative control changed")
    predicted = {"swa512":base, "plus_v9":mix(base,native,off), "plus_shuffled":mix(base,shuffled,off)}
    judge = ev.official_scorer()
    waves = {}
    for w in ev.GROUPS:
        rows = np.repeat(data[w],np.diff(off))
        args = [data[col][rows] for col in ("f","i","y")]
        scores = {k:ev.assess(a[rows],*args,judge) for k,a in predicted.items()}
        ndcg = {k:s["summary"]["ndcg"] for k,s in scores.items()}
        np.testing.assert_allclose(ndcg["swa512"],card["waves"][w]["ndcg"]["mean"],atol=1e-12,rtol=0)
        waves[w] = dict(ndcg=ndcg, versus_swa=check.summary(scores["plus_v9"],scores["swa512"],args[-1]),
                        versus_shuffle=check.summary(scores["plus_v9"],scores["plus_shuffled"],args[-1]))
    ok = all(waves[w][name]["delta"]>0 for w in ("early","late") for name in ("versus_swa","versus_shuffle"))
    result = dict(step=step,share=check.WEIGHT,reference_sha=ISSUED,inputs=info,waves=waves,eligible=ok,
                  selection="Fixed one-eighth native v9 weight from the earlier architecture comparison.",public=None)
    ev.write_report(check.HERE/f"swa-{step}.json",result)
    print("v9 versus SWA512",step, {w:r["versus_swa"]["delta"] for w,r in waves.items()},flush=True)
    return result


def release(step, result):
    _, oldfile = issued()
    keys,off = seed_pool.canonical("test")
    ref = ev.keyed_scores(oldfile,keys)
    native, receipt = source(step,"test",keys)
    if not result["eligible"] or receipt["ckpt_sha"]!=result["inputs"]["ckpt_sha"]:
        raise ValueError("Validation and test release are not aligned")
    values = mix(ref,native,off)
    out = check.HERE/f"submission-swa512-v9-{step}.parquet"
    with TemporaryDirectory(dir=check.HERE) as tmp:
        path = Path(tmp)/"test.parquet"
        ev.write_submission(keys.with_columns(pl.Series("score",values)),ev.TEMPLATE,path)
        restored = pl.read_parquet(path)
        template = pl.read_parquet(ev.TEMPLATE)
        if (restored.schema!=template.schema or not restored.select(ev.KEY).equals(template.select(ev.KEY))
                or not np.array_equal(ev.keyed_scores(path,keys).view("u4"),values.view("u4"))):
            raise ValueError("Submission does not reproduce the tested blend")
        if out.exists():
            if ev.sha(out)!=ev.sha(path):
                raise ValueError("Previously issued v9 overlay differs")
        else:
            os.link(path,out)
    ev.write_report(check.HERE/f"swa-{step}-test.json",dict(path=str(out),sha256=ev.sha(out),reference_sha=ISSUED,
                    native=receipt,validation_sha=ev.sha(check.HERE/f"swa-{step}.json"),rows=len(keys),feeds=len(off)-1))
