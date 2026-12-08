"""Give independently fine-tuned stages equal votes, keeping the published parent at one half."""
import argparse
import json

import numpy as np
import polars as pl
import torch

from . import progress, run, stage_series
from .. import evaluate as ev, seed_pool
from ..weight_average import after_fullft as ref


def average(scores, offsets):
    return np.mean([ev.standardized(x, offsets) for x in scores],axis=0).astype("f4")


def member(split, end, keys, off, selected=None):
    raw, receipt = progress.endpoints(split,end,keys)
    if selected is not None:
        raw = {k:v[selected] for k,v in raw.items()}
        keys = keys.filter(pl.Series(selected))
    scores, paths = progress.tuned_scores(split,end,keys,off,raw,receipt)
    return scores, dict(source_sha=receipt["sha256"], fullft=paths)


def validate(stages):
    keys, offsets = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    parent = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    issued, ext, rows, previous = ref.fullft_external(keys,data,parent)
    off = np.r_[0, np.diff(offsets)[ext].cumsum()]
    members,proof = {},{}
    for end in stages:
        members[end],proof[end] = member("val",end,keys,off,rows)
    np.testing.assert_array_equal(ref.half(parent[rows],members[200],off),issued)
    mixed = ref.half(parent[rows],average(list(members.values()),off),off)
    waves = {}
    judge = ev.official_scorer()
    for period in ("early","late"):
        mask = np.repeat(data[period][ext],np.diff(off))
        f,i,y = [data[k][rows][mask] for k in ("f","i","y")]
        before,after = [ev.assess(s[mask],f,i,y,judge) for s in (issued,mixed)]
        scored = before["summary"]["ndcg"]
        np.testing.assert_allclose(scored,previous["waves"][period]["candidate"],rtol=0,atol=1e-12)
        waves[period] = dict(feeds=len(before["ndcg"]),ft200=scored,pool=after["summary"]["ndcg"],
                             **ev.compare(after,before,y))
    note = dict(stages=stages,adapted_graph_weights=[1/len(stages)]*len(stages),parent_weight=.5,
                reference_test_sha=ref.ISSUED_FT, inputs=proof, waves=waves,
                eligible=all(row["delta"]>0 for row in waves.values()),public=None)
    ev.write_report(run.HERE / f"temporal-ensemble-{stages[-1]}.json",note)
    print(stages,{w:s["delta"] for w,s in waves.items()},flush=True)
    return note


def release(stages, result):
    if not result["eligible"]:
        return
    for end in stages[1:]:
        stage_series.pair(end,"test")
    keys,off = seed_pool.canonical("test")
    pairs = [member("test",end,keys,off) for end in stages]
    if len(keys)!=2_904_806 or len(off)-1!=28_595:
        raise ValueError("Official test set changed")
    payload = run.WORK / f"temporal-ensemble-{stages[-1]}.parquet"
    run.save_scores(keys.with_columns(pl.Series("score",average([x for x,_ in pairs],off))),payload)
    name = "submission-graph-fullft-"+"-".join(map(str,stages))+".parquet"
    receipt = ev.build_test(payload,run.HERE/name,.5)
    ev.write_report(run.HERE / f"temporal-ensemble-{stages[-1]}-test.json",
                    dict(**receipt, inputs={s:r[1] for s,r in zip(stages,pairs,strict=True)},
                         validation_sha=ev.sha(run.HERE/f"temporal-ensemble-{stages[-1]}.json")))
    print(receipt["path"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", choices=(384,512), type=int, required=True)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    stages = [s for s in (200,384,512) if s<=args.end]
    result = validate(stages)
    if args.release:
        release(stages,result)
