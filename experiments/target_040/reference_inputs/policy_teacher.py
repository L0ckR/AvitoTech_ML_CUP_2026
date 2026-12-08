"""Compare LambdaMART teachers on matched source slates with different evidence of random display."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.data import flatten

from neural_prepare import write_json
from ..full_graph import pool
from .blocks import NAMES, Source, order
from .residual_trees import PARAMS, SEQ
from .sequence import OUT as SEQUENCE


ARMS = ("ordered", "exploration")
FEATURES = [*NAMES, *SEQ, "category"]
SEED = 98723
RUN = Path(".cache/target040/reference-inputs/policy-teacher")


def matches(src, idx, excluded, rng):
    fr, _, _ = src.ranges(idx)
    with np.load(src.cache(int(idx)),allow_pickle=False) as z:
        prob = z["exploration"]
    # Match locally in time, length, history depth and anonymous status. Both sides use the whole slate.
    owner = src.feeds["user_id"].to_numpy()[fr]
    valid = ~np.isin(owner,excluded) & (src.n[fr]>=50)
    day = flatten.moscow_day(src.feeds["timestamp"].to_numpy()[fr]).astype("i8")
    cell = (((day*31+(src.n[fr]-1)//10)*5+np.minimum(src.h[fr]//64,4))*2+(owner==0))
    high = valid & (prob>=.7)
    low = valid & (prob<=.1)
    ordered, exploratory = [],[]
    for key in np.unique(cell[high]):
        h = rng.permutation(np.flatnonzero(high & (cell==key)))
        l = rng.permutation(np.flatnonzero(low & (cell==key)))
        n = min(len(h),len(l))
        if not n:
            continue
        h,l = h[:n],l[:n]
        use = (owner[h]==0)|(owner[l]==0)|(owner[h]!=owner[l])
        ordered.extend(l[use])
        exploratory.extend(h[use])
    return tuple(np.asarray(ids,"i8") for ids in (ordered,exploratory)),prob


def features(src, block):
    _,cr,_ = src.ranges(block)
    with np.load(src.cache(int(block)),allow_pickle=False) as z:
        dense = z["features"]
    sequence = np.load(SEQUENCE/src.split/f"{block:04d}.npy",allow_pickle=False)
    values = np.empty((len(dense),len(FEATURES)),"f2")
    values[:,:len(NAMES)] = dense
    values[:,len(NAMES):-1] = np.log1p(sequence)
    values[:,-1] = src.values("cand_category_id",cr)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prior-only teacher inputs")
    return values


def make_rosters(src, plan, excluded):
    rng = np.random.default_rng(SEED)
    rosters, counts, sums = {},np.zeros((2,3),"i8"),np.zeros(2)
    roster_hash = hashlib.sha256()
    for block in plan:
        fr,_,_ = src.ranges(block)
        arms,p = matches(src,int(block),excluded,rng)
        rosters[int(block)] = arms
        for j,ids in enumerate(arms):
            users = src.feeds["user_id"].to_numpy()[fr][ids]
            n = src.n[fr][ids]
            counts[j] += [len(ids),n.sum(),int((users==0).sum())]
            sums[j] += p[ids].sum(dtype="f8")
            roster_hash.update(np.asarray([block,j,len(ids)],"<i8").tobytes())
            roster_hash.update(src.feeds["feed_id"].to_numpy()[fr][ids].astype("<i8").tobytes())
    if counts[0,0] != counts[1,0] or not counts[0,0]:
        raise ValueError("Unbalanced matched slate counts")
    return rosters,dict(roster_sha=roster_hash.hexdigest(),by_arm={arm:dict(
        feeds=int(counts[j,0]),rows=int(counts[j,1]),anonymous=int(counts[j,2]),
        average_exploration=float(sums[j]/counts[j,0])) for j,arm in enumerate(ARMS)})


def fit_arm(src, rosters, j, info, args):
    arm = ARMS[j]
    expected = info["by_arm"][arm]
    x = np.empty((expected["rows"],len(FEATURES)),"f4")
    y = np.empty(expected["rows"],"i1")
    sizes = []
    at = 0
    for block, group in rosters.items():
        ids = np.sort(group[j])
        if not len(ids):
            continue
        fr,cr,_ = src.ranges(block)
        n = src.n[fr][ids]
        rows = flatten.rows_of_feeds(src.coff[fr][ids]-cr.start,n)
        stop = at+len(rows)
        x[at:stop] = features(src,block)[rows]
        y[at:stop] = src.values("cand_target",cr)[rows]
        at = stop
        sizes.append(n)
    groups = np.concatenate(sizes)
    if at!=len(y) or len(groups)!=expected["feeds"] or groups.sum()!=at:
        raise ValueError("Incomplete teacher groups")
    model = lgb.train(dict(PARAMS,num_threads=args.threads,num_leaves=15,min_data_in_leaf=400,
                           learning_rate=.06,seed=SEED),
                      lgb.Dataset(x,label=y,group=groups,feature_name=FEATURES,categorical_feature=["category"]),
                      num_boost_round=args.rounds)
    dest = args.run/(arm+".txt")
    tmp = dest.with_suffix(".partial")
    model.save_model(str(tmp))
    tmp.replace(dest)
    return model,dict(positives=int(y.sum(dtype="i8")),sha=pool.digest(dest))


def forecast(split, models, receipt, args):
    src = Source(split)
    pieces = []
    for block in order(len(src.n),split):
        fr,cr,_ = src.ranges(block)
        x = features(src,int(block)).astype("f4")
        n = src.n[fr]
        valid = np.repeat(n>=50,n)
        table = pl.DataFrame(dict(feed_id=np.repeat(src.feeds["feed_id"].to_numpy()[fr],n),
                                  item_id=src.values("cand_item_id",cr)))
        for name,model in zip(ARMS,models,strict=True):
            score = np.zeros(len(x),"f4")
            score[valid] = model.predict(x[valid],raw_score=True,num_threads=args.threads)
            table = table.with_columns(pl.Series(name,score))
        pieces.append(table)
    table = pl.concat(pieces)
    if len(table)!={"val":1389971,"test":2904806}[split] or table.select(pl.struct(pool.KEYS).n_unique()).item()!=len(table):
        raise ValueError("Incomplete teacher predictions")
    path = args.run/f"{split}.parquet"
    tmp = path.with_suffix(".partial")
    table.write_parquet(tmp)
    tmp.replace(path)
    write_json(path.with_suffix(".json"),dict(model_sha256=pool.digest(receipt),prediction_sha256=pool.digest(path),
                                             split=split,rows=len(table)))


def run(args):
    src = Source("train")
    excluded = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val","test")]))
    excluded = excluded[excluded>0]
    plan = order(len(src.n),"train")[:args.blocks]
    rosters,info = make_rosters(src,plan,excluded)
    info.update(blocks=plan.tolist(),inputs=FEATURES,rounds=args.rounds,seed=SEED,excluded_buyers=len(excluded),
                fit_order="temporal block, complete feed",lgb_version=lgb.__version__,code_sha=pool.digest(Path(__file__)))
    print(info["by_arm"],flush=True)
    receipt = args.run/"training.json"
    models = []
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["config"]!=info:
            raise ValueError("Cannot resume another source teacher recipe")
        for arm in ARMS:
            path = args.run/(arm+".txt")
            if pool.digest(path)!=old["weights"][arm]["sha"]:
                raise ValueError("Source teacher differs from its training receipt")
            models.append(lgb.Booster(model_file=str(path)))
    else:
        weights = {}
        for j,arm in enumerate(ARMS):
            model,weights[arm] = fit_arm(src,rosters,j,info,args)
            models.append(model)
            print(arm,weights[arm],flush=True)
        write_json(receipt,dict(config=info,weights=weights))
    for split in ("val","test"):
        forecast(split,models,receipt,args)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--blocks",type=int,default=256)
    p.add_argument("--rounds",type=int,default=100)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
