"""Validate the single frozen candidate-wise cold override and optionally write its local submission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from . import cold, evaluate as ft
from .. import evaluate as ev, seed_pool
from ..weight_average import collect, evaluate as study, forecast
from ..weight_average.transport.check import validation_scores


HERE=Path(__file__).resolve().parent
PROTOCOL=HERE/"cold-gate-protocol.md"
PROTOCOL_SHA="565ef6460b37531ba54d3e6f054e68d076c104364da68ed7f7bfbf1839d73594"
TRAIN_SHA="2ed4550f3b528d66131cb9ae42de28ea41852f1d5f0da8bcd08dab50e0754f5e"


def choose(issued, full, mask):
    if issued.dtype!=np.float32 or full.dtype!=np.float32 or mask.dtype!=bool or not (issued.shape==full.shape==mask.shape):
        raise ValueError("Expected aligned final float32 scores and a boolean membership indicator")
    if not np.isfinite(issued).all() or not np.isfinite(full).all():
        raise ValueError("Nonfinite final scores")
    return np.where(mask,full,issued)


def audit_order(keys, issued, full, mask):
    new=choose(issued,full,mask)
    if not np.array_equal(choose(issued,issued,mask).view("u4"),issued.view("u4")):
        raise ValueError("Identity input does not reproduce the issued scores")
    np.testing.assert_array_equal(new[~mask].view("u4"),issued[~mask].view("u4"))
    np.testing.assert_array_equal(new[mask].view("u4"),full[mask].view("u4"))
    warm_feed=keys["feed_id"].to_numpy()[~mask]
    warm_item=keys["item_id"].to_numpy()[~mask]
    order=lambda x:np.lexsort((warm_item,-x[~mask],warm_feed))
    np.testing.assert_array_equal(order(issued),order(new))
    return new,dict(rows=len(mask),cold_rows=int(mask.sum()),warm_rows=int((~mask).sum()),
                    identity_bits=True,warm_scores_and_pairwise_order_exact=True,cold_scores_exact=True)


def proof():
    if ev.sha(PROTOCOL)!=PROTOCOL_SHA:
        raise ValueError("Frozen cold-indicator protocol has changed")
    note=json.loads((collect.HERE/"endpoint-200.json").read_text())
    if (note["member"]!="pool" or note["weight"]!=.5 or note["release"]["sha256"]!=ft.run.ISSUED
            or ev.sha(Path(note["release"]["path"]))!=ft.run.ISSUED):
        raise ValueError("Wrong or changed issued graph200")
    return note


def frozen_val_mask(keys):
    info=json.loads((HERE/"cold-baseline.json").read_text())["membership"]
    path=HERE/info["packed_cold_mask_file"]
    arr=keys.select(ev.KEY).to_numpy(order="c").astype("<i4",copy=False)
    if (len(keys)!=info["val_rows"] or hashlib.sha256(arr.tobytes()).hexdigest()!=info["native_val_key_sha"]
            or ev.sha(path)!=info["packed_cold_mask_sha"] or info["native_train_manifest_sha"]!=TRAIN_SHA):
        raise ValueError("Frozen validation cold indicator no longer matches native keys")
    return np.unpackbits(np.frombuffer(path.read_bytes(),dtype="u1"),bitorder="little",count=len(keys)).astype(bool)


def mix(parent, neural, offsets):
    return ev.mixture(parent,neural,ev.standardized(parent,offsets),ev.standardized(neural,offsets),.5)


def validation(zero_only=False):
    proof()
    keys,offsets=seed_pool.canonical("val")
    with np.load(ev.DATA) as store:
        d=dict(store)
    issued,_,anchor_report=validation_scores(d)
    raw_path=forecast.forecast_path("val",200)
    if ev.sha(raw_path)!=anchor_report["input_sha"]:
        raise ValueError("Wrong source predictions")
    raw_table=pl.read_parquet(raw_path)
    if not raw_table.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Wrong native score order")
    all_cold=frozen_val_mask(keys)
    feeds=d["early"]|d["late"]
    sizes=np.diff(offsets)[feeds]
    keep=np.repeat(feeds,np.diff(offsets))
    off=np.r_[0,np.cumsum(sizes)]
    panel=keys.filter(pl.Series(keep))
    held_cold=all_cold[keep]
    issued=issued[keep]
    raw={n:raw_table[n].to_numpy()[keep] for n in ("last42","last666")}
    p=ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))[keep]
    rebuilt=mix(p,study.raw_model(raw,"last","pool",off),off)
    np.testing.assert_array_equal(rebuilt.view("u4"),issued.view("u4"))
    paths={}
    weights={}
    if zero_only:
        tuned={42:raw["last42"],666:raw["last666"]}
    else:
        tuned,paths=ft.pooled("val",panel,"temporal")
        weights={s:ev.sha(ft.run.WORK/"temporal"/f"adapted-{s}.pt") for s in (42,666)}
    full=mix(p,ft.neural_score(raw,tuned,off),off)
    gated,bits=audit_order(panel,issued,full,held_cold)
    f,i=panel["feed_id"].to_numpy(),panel["item_id"].to_numpy()
    y=d["y"][keep]
    judge=ev.official_scorer()
    waves={}
    for wave in ("early","late"):
        rows=np.repeat(d[wave][feeds],sizes)
        scores={name:ev.assess(v[rows],f[rows],i[rows],y[rows],judge)
                for name,v in (("issued",issued),("full",full),("cold_gate",gated))}
        out={key:value["summary"]["ndcg"] for key,value in scores.items()}
        np.testing.assert_allclose(out["issued"],anchor_report["waves"][wave]["scores"]["lastpool"],atol=1e-12,rtol=0)
        for name in ("issued","full"):
            paired=ev.compare(scores["cold_gate"],scores[name],y[rows])
            out["vs_"+name]={k:paired[k] for k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}
            out["vs_"+name]["rows_with_different_rank"]=int((scores["cold_gate"]["rank"]!=scores[name]["rank"]).sum())
        out["feeds"]=int(d[wave].sum())
        waves[wave]=out
    note=dict(protocol_sha=PROTOCOL_SHA,reference_sha=ft.run.ISSUED,source_forecast_sha=ev.sha(raw_path),
              train_key_manifest_sha=TRAIN_SHA,score_level="final graph/parent 0.5, float32",waves=waves,
              row_checks=bits,input_prediction_sha=paths,adapted_weights_sha=weights)
    if zero_only:
        note.update(stage="Original source logits supplied on both neural branches to quantify float32 renormalization.",
                    issued_rebuild_exact=True,identity_gate_exact=True, nested_float32_mismatches=int((issued.view("u4")!=full.view("u4")).sum()),
                    nested_float32_max_abs=float(np.max(np.abs(issued-full))))
        ev.write_report(HERE/"cold-gate-zero.json",note)
    else:
        reference=HERE/"temporal.json"
        if reference.is_file():
            rec=json.loads(reference.read_text())
            assert rec["inputs"]==paths
            for wave in waves:
                np.testing.assert_allclose(waves[wave]["full"],rec["waves"][wave]["candidate"],atol=1e-12,rtol=0)
        note["eligible"]=all(waves[w]["vs_"+ctrl]["delta"]>0 for w in waves for ctrl in ("full","issued"))
        ev.write_report(HERE/"cold-gate-validation.json",note)
    print({w:(row["cold_gate"],row["vs_issued"]["delta"],row["vs_full"]["delta"]) for w,row in waves.items()},flush=True)
    return note


def build(note):
    if not note.get("eligible",False):
        return None
    anchor=proof()
    template_sha=anchor["release"]["sample_sha256"]
    if ev.sha(ev.TEMPLATE)!=template_sha:
        raise ValueError("Official template changed")
    keys,off=seed_pool.canonical("test")
    issued=ev.keyed_scores(Path(anchor["release"]["path"]),keys)
    src=collect.WORK/"200-test-lastpool.parquet"
    raw_t=pl.read_parquet(src)
    if ev.sha(src)!=anchor["test_forecast_sha"] or not raw_t.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Invalid source forecast")
    parent_info=json.loads((ev.kernel.HERE/"submission.json").read_text())
    parent_file=ev.kernel.HERE/parent_info["file"]
    if ev.sha(parent_file)!=ev.PARENT_SHA:
        raise ValueError("Invalid fixed outer parent")
    parent=ev.keyed_scores(parent_file,keys)
    raw={n:raw_t[n].to_numpy() for n in ("last42","last666")}
    np.testing.assert_array_equal(mix(parent,study.raw_model(raw,"last","pool",off),off).view("u4"),issued.view("u4"))
    tuned,inputs=ft.pooled("test",keys,"temporal")
    for seed in (42,666):
        if ev.sha(ft.run.WORK/"temporal"/f"adapted-{seed}.pt")!=note["adapted_weights_sha"][seed]:
            raise ValueError("Test and validation used different adaptation weights")
    full=mix(parent,ft.neural_score(raw,tuned,off),off)
    cutoff=min(int(np.load(path,mmap_mode="r").min()) for path in (cold.SOURCE/"test").glob("*/timestamp.npy"))
    mask,identity,unique=cold.train_membership(keys["item_id"].to_numpy(),cutoff)
    assert identity["native_train_manifest_sha"]==TRAIN_SHA
    values,checks=audit_order(keys,issued,full,mask)
    out=HERE/"submission-graph200-temporal-cold-items.parquet"
    tmpkeys=pl.read_parquet(ev.TEMPLATE)
    with NamedTemporaryFile(dir=HERE,suffix=".parquet") as temp:
        tmp=Path(temp.name)
        ev.write_submission(keys.with_columns(pl.Series("score",values)),ev.TEMPLATE,tmp)
        frame=pl.read_parquet(tmp)
        if frame.schema!=tmpkeys.schema or not frame.select(ev.KEY).equals(tmpkeys.select(ev.KEY)):
            raise ValueError("Test output order or schema changed")
        np.testing.assert_array_equal(frame.sort(ev.KEY)["score"].to_numpy().view("u4"),values.view("u4"))
        try:
            os.link(tmp,out)
        except FileExistsError:
            if ev.sha(tmp)!=ev.sha(out):
                raise ValueError("Different submission already exists")
    rec=dict(path=str(out),sha=ev.sha(out),protocol_sha=PROTOCOL_SHA,validation_sha=ev.sha(HERE/"cold-gate-validation.json"),
             inputs=inputs,weights=note["adapted_weights_sha"],reference_sha=ft.run.ISSUED,template_sha=template_sha,
             train_manifest_sha=TRAIN_SHA,distinct_cold_test_ids=unique,public=None,**checks)
    ev.write_report(HERE/"cold-gate-submission.json",rec)
    return rec


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--check-zero",action="store_true")
    modes.add_argument("--release",action="store_true")
    args=p.parse_args()
    result=validation(args.check_zero)
    if args.release:
        build(result)
