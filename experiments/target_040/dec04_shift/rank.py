"""Measure equal-budget, source-only selectors under the same propensity-corrected rank loss."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .sample import ARMS, BUDGET, OUT, fp

STEPS = (32, 64, 96, 144)
REPORT = Path(__file__).parent
ENSEMBLES = {"strict": fit.OUT.parent/"dec04_ensemble/strict-content",
             "historical": fit.OUT.parent/"dec04_ensemble/historical-independent"}
WEIGHTS = (0., .03125, .0625, .125, .25, .5)
BAGS = {"mean-all": ARMS, "mean-density-joint": ("density", "joint"),
        "mean-random-density-joint": ("random", "density", "joint")}


def train_model(arm, features, n, y, prob, positions, info, dest):
    offset, exposure = fit.offsets(n,prob,positions,y)
    ds = lgb.Dataset(features, label=y, group=n, init_score=offset, feature_name=info["features"])
    params = dict(objective="lambdarank", label_gain=[0,1], lambdarank_truncation_level=80,
                  num_leaves=45, min_data_in_leaf=140, learning_rate=.065, max_bin=95,
                  feature_fraction=.88, lambda_l2=4, num_threads=3, force_col_wise=True,
                  verbosity=-1, seed=4837, deterministic=True)
    model = lgb.train(params, ds, num_boost_round=max(STEPS))
    model.save_model(dest/f"{arm}.lgb")
    audit = dict(feeds=len(n), candidates=len(y), clicked=int(y.sum()), randomized=exposure["exploration_groups"])
    (dest/f"{arm}-fit.json").write_text(json.dumps(audit)+"\n")
    print("fit",arm,audit,flush=True)


def train(arms):
    membership = np.load(OUT/"arms.npz")
    with np.load(OUT/"train/roster.npz") as archive:
        roster = dict(archive)
    sizes = np.diff(roster["starts"])
    x = np.load(OUT/"train/x.npy", mmap_mode="r")
    info = json.loads((OUT/"train/info.json").read_text())
    for arm in arms:
        selected = np.isin(roster["ids"], membership[arm])
        assert selected.sum() == BUDGET and fp(roster["ids"][selected]) == fp(membership[arm])
        lookup = np.repeat(selected, sizes)
        features = fit.prepare_x(x, info, lookup)
        train_model(arm,features,sizes[selected],roster["labels"][lookup],roster["p"][selected],roster["positions"][lookup],info,OUT)
        del features, lookup
        gc.collect()

def paired(a,b,y,table,masks):
    va = scores.pack(a,y,table,masks["all"])
    vb = scores.pack(b,y,table,masks["all"])
    users,feeds = [table[k].to_numpy() for k in ("user_id", "feed_id")]
    return {name:blend.pair(va[m],vb[m],users[m],feeds[m]) for name,m in masks.items()}


def evaluate():
    table, rowfeed, keys = blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,rowfeed,keys)
    masks = blend.wave_masks(table)
    y = labels["target"].to_numpy()
    n = table["M"].to_numpy()
    e = masks["early"]
    use = e[rowfeed]
    ne = n[e]
    xe, info, _ = fit.matrix("val")
    xv = fit.prepare_x(xe,info)
    small_x = xv[use]
    def early(v):
        return float(ndcg_per_feed(v,y[use],np.cumsum(ne)-ne,ne).mean())
    def official(v):
        return scores.official_report(labels,v,table,rowfeed,masks)[0]
    report = dict(sample=json.loads((OUT/"sample.json").read_text()),arms={},ensembles={})
    early_grid = {}
    vals = {}
    for arm in ARMS:
        model = lgb.Booster(model_file=str(OUT/f"{arm}.lgb"))
        curve = {t:early(model.predict(small_x,num_iteration=t,num_threads=3).astype("f")) for t in STEPS}
        steps = max(curve,key=curve.get)
        val = normalize(model.predict(xv,num_iteration=steps,num_threads=3).astype("f"),n)
        np.save(OUT/f"{arm}-val.npy",val)
        vals[arm] = val
        early_grid[arm] = curve[steps]
        report["arms"][arm] = dict(steps=steps, early_by_step=curve, fit=json.loads((OUT/f"{arm}-fit.json").read_text()),
                                   waves=official(val))
        if arm != "uniform":
            report["arms"][arm]["vs_uniform"] = paired(val,vals["uniform"],y,table,masks)
        print(arm,report["arms"][arm]["waves"],flush=True)
    del small_x,xv
    best = max(early_grid,key=early_grid.get)
    report["best_single"] = best
    for arm,members in BAGS.items():
        val = np.mean([vals[m] for m in members],axis=0).astype("f")
        vals[arm] = val
        early_grid[arm] = early(val[use])
        report["arms"][arm] = dict(members=members,waves=official(val),vs_uniform=paired(val,vals["uniform"],y,table,masks))
        np.save(OUT/f"{arm}-val.npy",val)
    source_choice = max(early_grid,key=early_grid.get)
    report["source_choice"] = source_choice
    for name,folder in ENSEMBLES.items():
        temporal = normalize(np.load(folder/"temporal-val.npy"),n)
        oof = normalize(np.load(folder/"oof-val.npy"),n)
        grid = {(arm,w):early((1-w)*temporal[use]+w*val[use]) for arm,val in vals.items() for w in WEIGHTS}
        chosen = max(grid,key=grid.get)
        arm,w = chosen
        mix = (1-w)*oof + w*vals[arm]
        forward = (1-w)*temporal + w*vals[arm]
        np.save(OUT/f"{name}-oof-val.npy",mix)
        np.save(OUT/f"{name}-temporal-val.npy",forward)
        report["ensembles"][name] = dict(arm=arm,weight=w,base_artifacts={f:blend.sha256(folder/f) for f in ("oof-val.npy","temporal-val.npy","test.npy")},
                    early_grid={str(key):v for key,v in grid.items()},
                    temporal_late=official(forward)["late"],base_temporal_late=official(temporal)["late"],
                    waves=official(mix),control=official(oof),paired=paired(mix,oof,y,table,masks))
        print("ensemble",name,arm,w,report["ensembles"][name]["waves"],flush=True)
    tt, _, keys = blend.load_split(blend.FLAT,"test",scores.ALIGN["test"])
    tn = tt["M"].to_numpy()
    tx, ti, _ = fit.matrix("test")
    tx = fit.prepare_x(tx,ti)
    for arm in ARMS:
        model = lgb.Booster(model_file=str(OUT/f"{arm}.lgb"))
        v = normalize(model.predict(tx,num_iteration=report["arms"][arm]["steps"],num_threads=3).astype("f"),tn)
        np.save(OUT/f"{arm}-test.npy",v)
    for arm,members in BAGS.items():
        np.save(OUT/f"{arm}-test.npy",np.mean([np.load(OUT/f"{m}-test.npy") for m in members],axis=0).astype("f"))
    for name,arm in (("single",best),("source",source_choice)):
        report["arms"][arm][name+"_test"] = blend.serialize_submission(OUT/f"{name}-submission.parquet",np.load(OUT/f"{arm}-test.npy"),keys,blend.TEMPLATE)
    for name,folder in ENSEMBLES.items():
        arm,w = [report["ensembles"][name][k] for k in ("arm","weight")]
        base = normalize(np.load(folder/"test.npy"),tn)
        v = (1-w)*base + w*np.load(OUT/f"{arm}-test.npy")
        np.save(OUT/f"{name}-test.npy",v)
        report["ensembles"][name]["test"] = blend.serialize_submission(OUT/f"{name}-submission.parquet",v,keys,blend.TEMPLATE)
    for dest in (OUT/"results.json", REPORT/"results.json"):
        dest.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","evaluate"])
    p.add_argument("arms",nargs="*")
    args = p.parse_args()
    if args.stage == "train":
        train(args.arms or ARMS)
    else:
        evaluate()
