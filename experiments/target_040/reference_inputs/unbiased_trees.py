"""Compare ordinary and position-debiased LambdaMART on identical, fully observed displays."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from avito_ranker.data import flatten

from neural_prepare import write_json
from ..full_graph import pool
from .blocks import Source, order
from .policy_teacher import FEATURES, features


RUN = Path(".cache/target040/reference-inputs/unbiased-trees")
ARMS = ("ordinary", "shuffled_position", "unbiased")
PARAMS = dict(objective="rank:ndcg", tree_method="hist", device="cpu", learning_rate=.08,
              max_depth=5, max_leaves=23, grow_policy="lossguide", max_bin=63, min_child_weight=12.,
              reg_lambda=8., lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4,
              lambdarank_bias_norm=2., seed=90741, verbosity=1)


def roster(src, plan, banned):
    parts, sizes, feeds = {}, [], []
    inspected, all_rows = 0, 0
    for part in plan:
        fr, cr, _ = src.ranges(part)
        m, owner = src.n[fr], src.feeds["user_id"].to_numpy()[fr]
        allowed = ~np.isin(owner, banned)
        inspected += int(allowed.sum())
        all_rows += int(m[allowed].sum())
        starts = src.coff[fr]-cr.start
        pos = src.values("cand_pos",cr)
        rows = np.arange(len(pos))
        sorted_rows = np.lexsort((rows,pos,np.repeat(np.arange(len(m)),m)))
        actual = pos[sorted_rows]
        indices = rows-np.repeat(starts,m)
        complete = np.add.reduceat((actual!=indices).astype("i4"),starts)==0
        keep = complete & allowed
        parts[int(part)] = sorted_rows[np.repeat(keep,m)].astype("i4")
        sizes.append(m[keep])
        feeds.append(src.feeds["feed_id"].to_numpy()[fr][keep])
    groups = np.concatenate(sizes)
    ids = np.concatenate(feeds)
    if not len(ids) or len(np.unique(ids))!=len(ids) or groups.sum()!=sum(map(len,parts.values())):
        raise ValueError("Displayed slate roster mismatch")
    return parts,groups,dict(eligible_feeds=inspected, eligible_candidates=all_rows, fitted_feeds=len(ids),
        fitted_candidates=int(groups.sum()), size_quantiles=np.quantile(groups,[0,.25,.5,.75,.95,1]).tolist(),
        feeds_sha=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest())


def matrix(src, parts, groups):
    x=np.empty((groups.sum(),len(FEATURES)),"f4")
    y=np.empty(len(x),"i1")
    at=0
    for part,rows in parts.items():
        if len(rows):
            _,cr,_=src.ranges(part)
            sl=slice(at,at+len(rows))
            x[sl]=features(src,part)[rows]
            y[sl]=src.values("cand_target",cr)[rows]
            at+=len(rows)
    if at!=len(y) or not np.all((y==0)|(y==1)):
        raise ValueError("Incomplete ranking labels")
    return x,y


def predict(models, split, args, receipt):
    src=Source(split)
    pieces=[]
    for part in order(len(src.n),split):
        fr,cr,_=src.ranges(part)
        x=features(src,int(part)).astype("f4")
        for model in models.values():
            if model.feature_names!=FEATURES:
                raise ValueError("Test feature ordering differs")
        pieces.append(pl.DataFrame(dict(feed_id=np.repeat(src.feeds["feed_id"].to_numpy()[fr],src.n[fr]),
            item_id=src.values("cand_item_id",cr),**{k:m.inplace_predict(x,validate_features=False) for k,m in models.items()})))
    frame=pl.concat(pieces)
    if (frame.height!={"val":1389971,"test":2904806}[split]
            or frame.select(pl.struct(pool.KEYS).n_unique()).item()!=frame.height
            or not np.isfinite(frame.select(ARMS).to_numpy()).all()):
        raise ValueError("Invalid source-ranker predictions")
    path=args.run/f"{split}.parquet"
    tmp=path.with_suffix(".partial")
    frame.write_parquet(tmp)
    tmp.replace(path)
    write_json(path.with_suffix(".json"),dict(model_sha256=pool.digest(receipt),prediction_sha256=pool.digest(path),
                                              rows=frame.height,split=split))


def run(args):
    src = Source("train")
    banned = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val","test")]))
    banned = banned[banned>0]
    plan=order(len(src.n),"train")[:args.blocks].tolist()
    selected,groups,proof=roster(src,plan,banned)
    config=dict(roster=proof,plan=plan,excluded_users=len(banned),parameters=PARAMS,rounds=args.rounds,
                feature_names=FEATURES,source_positions="Every included slate has exactly observed positions 0..M-1",
                version=xgb.__version__,seed_order=99937,code_sha=pool.digest(Path(__file__)))
    print("roster", proof, flush=True)
    meta=args.run/"training.json"
    models={}
    if meta.exists():
        saved=json.loads(meta.read_text())
        if saved["config"]!=config:
            raise ValueError("Source ranker recipe changed")
        for arm in ARMS:
            file=args.run/f"{arm}.ubj"
            if pool.digest(file)!=saved["weights"][arm]:
                raise ValueError("Missing trained source ranker")
            models[arm]=xgb.Booster(model_file=file)
            models[arm].set_param({"nthread":args.threads})
    else:
        x,y=matrix(src,selected,groups)
        kwargs=dict(group=groups.astype("u4"),max_bin=PARAMS["max_bin"],nthread=args.threads,
                    feature_names=FEATURES,feature_types=["q"]*(len(FEATURES)-1)+["c"])
        data=xgb.QuantileDMatrix(x,label=y,**kwargs)
        weights={}
        for arm in ("ordinary","unbiased","shuffled_position"):
            if arm=="shuffled_position":
                # Preserve candidates, labels, and groups. Only the alleged display order changes.
                rng=np.random.default_rng(config["seed_order"])
                index=np.lexsort((rng.random(len(x)),np.repeat(np.arange(len(groups)),groups)))
                data=xgb.QuantileDMatrix(x[index],label=y[index],**kwargs)
                del index
            params=dict(PARAMS,nthread=args.threads,lambdarank_unbiased=arm!="ordinary")
            print("training",arm,flush=True)
            model=xgb.train(params,data,num_boost_round=args.rounds,verbose_eval=False)
            path=args.run/f"{arm}.ubj"
            tmp=args.run/f"{arm}.partial.ubj"
            model.save_model(tmp)
            tmp.replace(path)
            weights[arm]=pool.digest(path)
            models[arm]=model
        positives=int(y.sum(dtype="i8"))
        del x,y,data
        write_json(meta,dict(config=config,positives=positives,weights=weights))
    for split in ("val","test"):
        predict(models,split,args,meta)
    write_json(Path(__file__).with_name("unbiased-source.json"),json.loads(meta.read_text()))
    print("complete",list(models),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--blocks",type=int,default=256)
    p.add_argument("--rounds",type=int,default=96)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    args.run.mkdir(exist_ok=True,parents=True)
    with (args.run/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
