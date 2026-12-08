"""Diagnose the fixed temporal graph200 full fine-tune by historical candidate item membership."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl

from . import evaluate as ft
from .. import evaluate as ev
from ..train_collab import export as donors
from ..weight_average import forecast
from ..weight_average.transport.check import validation_scores
from ...sequential_transducer.data import ROOT as SOURCE


HERE = Path(__file__).resolve().parent
GROUPS = ("all_positive_items_cold", "all_positive_items_warm", "mixed_positive_items")


def train_membership(item, first_query):
    """Input contains only native item IDs, feed IDs, boundaries and timestamps."""
    if item.min() <= 0:
        raise ValueError("Candidate identity missing in validation")
    seen = np.zeros(int(item.max()) + 1, bool)
    fingerprint = hashlib.sha256()
    rows = feeds = last_ts = 0
    paths = sorted((SOURCE/"train").glob("[0-9][0-9][0-9]"))
    if len(paths) != 512:
        raise ValueError("Incomplete train inventory")
    for k, path in enumerate(paths):
        if int(path.name) != k:
            raise ValueError("Incomplete or duplicated native train shard")
        values, ids, lengths, ts = (np.load(path/(s+".npy"),mmap_mode="r")
                                    for s in ("iid","feed","size","timestamp"))
        if values.min() <= 0 or values.dtype != np.dtype("i4") or values.size != lengths.sum():
            raise ValueError("Invalid native item sequence")
        raw_keys = np.column_stack((np.repeat(ids, lengths),values)).astype("<i4")
        key_sha = hashlib.sha256(raw_keys.view("u1")).hexdigest()
        source = json.loads(donors.path(k).with_suffix(".json").read_text())
        if key_sha != source["native_key_sha256"] or len(values) != source["rows"]:
            raise ValueError("Native train candidates differ from the independently checked full export")
        fingerprint.update(f"{k:03d} {key_sha}\n".encode("ascii"))
        last_ts = max(last_ts,int(ts.max()))
        rows += len(values)
        feeds += len(ids)
        seen[values[values<len(seen)]] = True
    if rows != 246_745_836 or feeds != 3_151_208 or last_ts >= first_query:
        raise ValueError("Train extent does not precede official evaluation")
    cold = ~seen[item]
    unique = np.unique(item)
    return cold,dict(parts=512,train_feeds=feeds,train_candidate_occurrences=rows,
                     native_train_manifest_sha=fingerprint.hexdigest(),latest_train=last_ts),int((~seen[unique]).sum())


def membership(feed, item, first_val):
    cold,source,n_unique_cold=train_membership(item,first_val)
    key_sha = hashlib.sha256(np.column_stack((feed,item)).astype("<i4").tobytes()).hexdigest()
    packed = np.packbits(cold,bitorder="little")
    result = HERE/"cold-validation.bits"
    with NamedTemporaryFile(dir=HERE) as tmp:
        tmp.write(packed.tobytes())
        tmp.flush()
        try:
            os.link(tmp.name,result)
        except FileExistsError:
            if result.read_bytes()!=packed.tobytes():
                raise ValueError("Previously frozen label-free cold membership changed")
    return cold, dict(**source,first_val=int(first_val),native_val_key_sha=key_sha,val_rows=len(item),
                      val_rows_cold=int(cold.sum()),val_distinct_ids=len(np.unique(item)),
                      val_distinct_cold_ids=n_unique_cold,
                      packed_cold_mask_sha=hashlib.sha256(packed).hexdigest(),
                      packed_cold_mask_file=result.name, mask_encoding="uint8, little bitorder; true=cold; sorted feed_id,item_id")


def score(include_tuned):
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Validation archive changed")
    with np.load(ev.DATA) as store:
        cold, provenance=membership(store["f"],store["i"],store["t"].min())
        data=dict(store)
    ev.validate_groups(data)
    incumbent,_,snap=validation_scores(data)
    select = data["early"]|data["late"]
    n = np.diff(data["off"])[select]
    rows = np.repeat(select,np.diff(data["off"]))
    f,i,y=(data[k][rows] for k in ("f","i","y"))
    base,held_cold = incumbent[rows],cold[rows]
    off=np.r_[0,np.cumsum(n)]
    k=np.add.reduceat(y.astype("i4"),off[:-1])
    k_cold=np.add.reduceat((held_cold*y).astype("i4"),off[:-1])
    if not np.all(k>0):
        raise ValueError("Encountered held-out slate without a positive")
    slices=dict(zip(GROUPS,(k_cold==k,k_cold==0,(k_cold>0)&(k_cold<k))))
    np.testing.assert_array_equal(np.stack(list(slices.values())).sum(0),np.ones(len(k)))
    candidate=None
    inputs={}
    official_run=None
    if include_tuned:
        keys=pl.DataFrame(dict(feed_id=f,item_id=i))
        predictions,inputs=ft.pooled("val",keys,"temporal")
        src_path=forecast.forecast_path("val",200)
        assert ev.sha(src_path)==snap["input_sha"]
        frame=pl.read_parquet(src_path)
        if not frame.select(ev.KEY).equals(pl.DataFrame(dict(feed_id=data["f"],item_id=data["i"]))):
            raise ValueError("Wrong source candidates")
        raw={name:frame[name].to_numpy()[rows] for name in ("last42","last666")}
        neural=ft.neural_score(raw,predictions,off)
        parent=ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))[rows]
        candidate=ev.mixture(parent,neural,ev.standardized(parent,off),ev.standardized(neural,off),.5)
        reference=HERE/"temporal.json"
        if reference.is_file():
            official_run=json.loads(reference.read_text())
            if official_run["inputs"]!=inputs:
                raise ValueError("Different tuning weights or scores in temporal evaluation")
    judge=ev.official_scorer()
    old=ev.assess(base,f,i,y,judge)
    updated=ev.assess(candidate,f,i,y,judge) if include_tuned else None
    def measure(mask):
        top_y=y[old["top"][mask]]
        result=dict(feeds=int(mask.sum()),candidates=int(n[mask].sum()),positives=int(k[mask].sum()),
                    positive_items_cold=int(k_cold[mask].sum()),source_ndcg=float(old["ndcg"][mask].mean()),
                    source_top1_positive=int(top_y.sum()),source_top1_rate=float(top_y.mean()))
        if updated is not None:
            new_y=y[updated["top"][mask]]
            result.update(candidate_ndcg=float(updated["ndcg"][mask].mean()),
                          delta=float((updated["ndcg"][mask]-old["ndcg"][mask]).mean()),
                          candidate_top1_positive=int(new_y.sum()),candidate_top1_rate=float(new_y.mean()),
                          top1_helped=int((new_y>top_y).sum()),top1_hurt=int((new_y<top_y).sum()),
                          top1_changed=int((updated["top"][mask]!=old["top"][mask]).sum()))
        return result
    waves={}
    for wave in ("early","late"):
        chosen=data[wave][select]
        whole=measure(chosen)
        cells={tag:measure(chosen&subgroup) for tag,subgroup in slices.items()}
        official_mask=np.repeat(chosen,n)
        test_args=(f[official_mask],i[official_mask],y[official_mask],judge)
        ground=ev.assess(base[official_mask],*test_args)
        np.testing.assert_allclose(whole["source_ndcg"],snap["waves"][wave]["scores"]["lastpool"],atol=1e-12,rtol=0)
        if include_tuned:
            tuned=ev.assess(candidate[official_mask],*test_args)
            direct=ev.compare(tuned,ground,y[official_mask])
            np.testing.assert_allclose(direct["delta"],whole["delta"],atol=1e-12,rtol=0)
            for field in ("top1_helped","top1_hurt","top1_changed"):
                assert direct[field]==whole[field]
            if official_run:
                np.testing.assert_allclose(official_run["waves"][wave]["delta"],whole["delta"],atol=1e-12,rtol=0)
        counts=["feeds","candidates","positives","positive_items_cold","source_top1_positive"]
        means=["source_ndcg","source_top1_rate"]
        if include_tuned:
            counts+=["candidate_top1_positive","top1_helped","top1_hurt","top1_changed"]
            means+=["candidate_ndcg","candidate_top1_rate","delta"]
        for name in counts:
            assert sum(v[name] for v in cells.values())==whole[name]
        for name in means:
            recomputed=sum(v["feeds"]*v[name] for v in cells.values())/whole["feeds"]
            np.testing.assert_allclose(recomputed,whole[name],atol=1e-12,rtol=0)
        waves[wave]=dict(overall=whole,by_positive_items=cells)
        print(wave,whole,cells,flush=True)
    return dict(membership=provenance,validation_sha=ev.DATA_SHA,source_sha=snap["input_sha"],
                reference_submission_sha=ft.run.ISSUED, source="issued graph200 including its parent",
                temporal_forecasts=inputs,compares_full_temporal_finetune=include_tuned,
                recipe="50% source and 50% temporal full-FT on the graph side; 50% outer parent",
                grouping="Membership frozen without labels; complete feeds grouped retrospectively on validation positives only.",
                waves=waves)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal",action="store_true",help="Add the completed fixed temporal FT forecast")
    args=parser.parse_args()
    result=score(args.temporal)
    ev.write_report(HERE/("cold-temporal.json" if args.temporal else "cold-baseline.json"),result)
