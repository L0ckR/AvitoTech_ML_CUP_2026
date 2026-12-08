"""Estimate candidate-level domain odds from a label-free sample, grouped by buyer."""
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .rank import ENSEMBLES, paired
from .sample import OUT, RANDOM_SEED

CAP = 16
FOLDS = 3
WEIGHTS = (-.3, -.15, -.075, -.03, 0., .03, .075, .15, .3)
ARMS = ("uniform", "joint")


def load(split):
    path = (OUT if split=="train" else fit.OUT)/split
    x = np.load(path/"x.npy",mmap_mode="r")
    info = json.loads((path/"info.json").read_text())
    # Whitelist inputs; the selection and this classifier never read click labels or position.
    with np.load(path/"roster.npz") as a:
        ids = a["ids"]
        starts = a["starts"]
    table = pl.read_parquet(fit.FLAT/split/"feeds.parquet",columns=["fidx","user_id","feed_id"])[ids]
    users,feeds = [table[k].to_numpy().astype("i8") for k in ("user_id","feed_id")]
    folds = np.remainder(np.where(users>0,users,-feeds-1)*2654435761 + 717, FOLDS)
    return x,info,ids,starts,folds


def sample(x, info, groups, sizes, starts, key):
    # Each source feed receives equal weight regardless of slate size.
    rng = np.random.default_rng(key)
    rows = (starts[groups,None] + (rng.random((len(groups),CAP))*sizes[groups,None]).astype("i8")).ravel()
    return fit.prepare_x(x,info,rows)


def train_domain():
    sx, info, ids, starts, sf = load("train")
    tx, ti, tids, tstart, tf = load("test")
    vx, vi, vids, vstart, vf = load("val")
    memberships = np.load(OUT/"arms.npz")
    ng = np.arange(len(tids))
    sampled_test = sample(tx,ti,ng,np.diff(tstart),tstart,RANDOM_SEED+72)
    yvrows, ytrows = np.repeat(vf,np.diff(vstart)), np.repeat(tf,np.diff(tstart))
    result = {}
    for arm in ARMS:
        sel = np.searchsorted(ids,memberships[arm])
        np.testing.assert_array_equal(ids[sel],memberships[arm])
        sampled_source = sample(sx,info,sel,np.diff(starts),starts,RANDOM_SEED+71)
        x = np.concatenate((sampled_source,sampled_test))
        f = np.repeat(np.r_[sf[sel],tf],CAP)
        target = np.arange(len(f)) >= len(sampled_source)
        pred = np.zeros(len(f),"f")
        logits = {"val":np.empty(len(yvrows),"f"),"test":np.empty(len(ytrows),"f")}
        for k in range(FOLDS):
            ds = lgb.Dataset(x[f!=k],label=target[f!=k],feature_name=info["features"])
            model = lgb.train(dict(objective="binary",num_leaves=28,min_data_in_leaf=140,learning_rate=.06,
                              lambda_l2=5,max_bin=95,num_threads=3,force_col_wise=True,verbosity=-1,
                              seed=RANDOM_SEED,deterministic=True),ds,num_boost_round=144)
            pred[f==k] = model.predict(x[f==k],num_threads=3)
            for split,data,meta,folds in (("val",vx,vi,yvrows),("test",tx,ti,ytrows)):
                rows = np.flatnonzero(folds == k)
                for chunk in np.array_split(rows,1+len(rows)//262144):
                    logits[split][chunk] = model.predict(fit.prepare_x(data,meta,chunk),raw_score=True,num_threads=3)
            model.save_model(OUT/f"candidate-{arm}-fold{k}.lgb")
        result[arm] = dict(oof_auc=float(roc_auc_score(target,pred)),train_feeds=len(sel),test_feeds=len(tids),
                           train_candidate_draws=len(sampled_source),test_candidate_draws=len(sampled_test))
        print("candidate-domain",arm,result[arm],flush=True)
        for split,l in logits.items():
            assert np.isfinite(l).all()
            np.save(OUT/f"candidate-{arm}-{split}.npy",l)
    return result


def sources(split,table):
    n = table["M"].to_numpy()
    r = np.repeat(np.arange(len(n)),n)
    ret = {}
    for arm in ARMS:
        x = np.load(OUT/f"candidate-{arm}-{split}.npy")
        centered = x-(np.add.reduceat(x.astype("d"),np.cumsum(n)-n)/n)[r]
        ret[arm,"logodds"] = centered.astype("f")
        ret[arm,"slate_z"] = normalize(x,n)
    return ret


def evaluate(domain):
    table, r, keys = blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,r,keys)
    masks = blend.wave_masks(table)
    y = labels["target"].to_numpy()
    early = masks["early"]
    use = early[r]
    n = table["M"].to_numpy()
    vals = sources("val",table)
    selected_source = json.loads((OUT/"results.json").read_text())["source_choice"]
    test_table, _, test_keys = blend.load_split(blend.FLAT,"test",scores.ALIGN["test"])
    tests = sources("test",test_table)
    ops = {}
    for name in ("uniform","source",*ENSEMBLES):
        if name in ("uniform","source"):
            chosen = "uniform" if name == "uniform" else selected_source
            oof = forward = np.load(OUT/f"{chosen}-val.npy")
            base_test = np.load(OUT/f"{chosen}-test.npy")
        else:
            folder = ENSEMBLES[name]
            oof,forward = [normalize(np.load(folder/(mode+"-val.npy")),n) for mode in ("oof","temporal")]
            base_test = normalize(np.load(folder/"test.npy"),test_table["M"].to_numpy())
        grid = {}
        for (arm,transform),candidate in vals.items():
            for w in WEIGHTS:
                s = forward[use]+w*candidate[use]
                grid[arm,transform,w] = float(scores.pack(s,y[use],table.filter(early),np.ones(early.sum(),bool)).mean())
        arm,transform,w = max(grid,key=grid.get)
        src = vals[arm,transform]
        v, vt = oof+w*src, forward+w*src
        test = base_test+w*tests[arm,transform]
        np.save(OUT/f"candidate-{name}-oof-val.npy",v)
        np.save(OUT/f"candidate-{name}-temporal-val.npy",vt)
        np.save(OUT/f"candidate-{name}-test.npy",test)
        ops[name] = dict(choice=[arm,transform,w],early_grid={str(k):s for k,s in grid.items()},
                         waves=scores.official_report(labels,v,table,r,masks)[0],
                         control=scores.official_report(labels,oof,table,r,masks)[0],
                         temporal_late=scores.official_report(labels,vt,table,r,{"late":masks["late"]})[0]["late"],
                         control_temporal_late=scores.official_report(labels,forward,table,r,{"late":masks["late"]})[0]["late"],
                         vs_control=paired(v,oof,y,table,masks),
                         test=blend.serialize_submission(OUT/f"candidate-{name}-submission.parquet",test,test_keys,blend.TEMPLATE))
        print("candidate-mix",name,arm,transform,w,ops[name]["waves"],flush=True)
    res = dict(domain=domain,rank=ops)
    for p in (OUT/"candidate.json",Path(__file__).parent/"candidate.json"):
        p.write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    evaluate(train_domain())
