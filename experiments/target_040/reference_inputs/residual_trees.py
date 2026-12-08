"""Fit LambdaMART residuals to pretrained neural scores on earlier randomized feeds."""
import argparse
import fcntl
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..full_graph import pool
from ..swing.measure import fit, ndcg, offsets
from ..trajectory import adapter as trajectory
from . import audience_age
from .blocks import NAMES, Source, order
from .event_counts import COLUMNS as EVENT_COLS
from .sequence import OUT as SEQUENCE


SHARES = (0., .25, .5, 1.)
ROUNDS = 50
BASE = ("r02", "graph")
ITEMS = ("frequency", "position")
SEQ = ("seq_cv_invd20", "seq_cv_pop", "seq_cv_norm")
PARAMS = dict(objective="lambdarank", lambdarank_truncation_level=300, label_gain=[0,1],
              metric="None", num_leaves=7, min_data_in_leaf=600, learning_rate=.045, max_bin=63,
              lambda_l2=8., deterministic=True, force_col_wise=True, verbosity=-1, seed=71103)


def slate_features(frame, split):
    src = Source(split)
    pieces = []
    for part in order(len(src.n), split):
        fr, cr, _ = src.ranges(part)
        with np.load(src.cache(int(part)), allow_pickle=False) as z:
            dense = z["features"]
        seq = np.load(SEQUENCE/split/f"{part:04d}.npy", allow_pickle=False)
        if seq.shape != (len(dense),3):
            raise ValueError("Incorrect sequence feature shape")
        table = pl.DataFrame({"feed_id":np.repeat(src.feeds["feed_id"].to_numpy()[fr],src.n[fr]),
                              "item_id":src.values("cand_item_id",cr)})
        pieces.append(table.with_columns(*[pl.Series(n,dense[:,j].astype("f4")) for j,n in enumerate(NAMES)],
                                        *[pl.Series(n,np.log1p(seq[:,j])) for j,n in enumerate(SEQ)]))
    return frame.select(pool.KEYS).join(pl.concat(pieces), on=pool.KEYS, how="left",
                                        validate="1:1", maintain_order="left")


def data(args, split):
    frame, features, _, starts = pool.design(args, split)
    dense = slate_features(frame, split)
    names = [*BASE, *ITEMS, *NAMES, *SEQ]
    if args.event_counts:
        source = pl.read_parquet(args.event_counts)
        dense = dense.join(source, on="item_id", how="left", validate="m:1", maintain_order="left")
        dense = dense.with_columns(pl.col(EVENT_COLS).cast(pl.Float32).log1p())
        names.extend(EVENT_COLS)
    if getattr(args, "audience_age", None):
        dense = dense.join(audience_age.read(args.audience_age), on="item_id", how="left",
                           validate="m:1", maintain_order="left")
        names.extend(audience_age.NAMES)
    if getattr(args, "encoder_dir", None):
        source, _ = trajectory.read(args.encoder_dir, split)
        dense = dense.join(source, on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
        names.extend([*trajectory.PRIOR, *trajectory.PERSONAL])
    x = np.column_stack([features[n] if n in (*BASE,*ITEMS) else dense[n].to_numpy() for n in names]).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite or missing ranking features")
    return frame, x, starts, names


def arm_columns(names):
    arms = {"slate":names.index(SEQ[0]), "sequence":names.index(SEQ[-1])+1}
    if EVENT_COLS[0] in names:
        arms.update(event_total=names.index(EVENT_COLS[0])+1, event_types=names.index(EVENT_COLS[-1])+1)
    if audience_age.NAMES[0] in names:
        arms["audience_arrivals"] = names.index(audience_age.NAMES[-1])+1
    if trajectory.PRIOR[0] in names:
        arms.update(encoder_prior=names.index(trajectory.PRIOR[-1])+1, encoder_history=names.index(trajectory.PERSONAL[-1])+1)
    return arms


def train_pair(x, y, feeds, keep, apply, names, threads):
    initial, weights = fit(x[:,:len(BASE)], y, feeds, keep)
    groups = offsets(feeds[keep])[1]
    deltas, models = {}, {}
    for arm, count in arm_columns(names).items():
        dataset = lgb.Dataset(x[keep,:count], label=y[keep], group=groups, init_score=initial[keep],
                              feature_name=names[:count])
        model = lgb.train(dict(PARAMS, num_threads=threads), dataset, num_boost_round=ROUNDS)
        deltas[arm] = model.predict(x[apply,:count], raw_score=True, num_threads=threads).astype("f4")
        models[arm] = model
    return initial[apply], deltas, weights, models


def train(args):
    frame, x, starts, names = data(args,"val")
    f, u, t, y = [frame[n].to_numpy() for n in ("feed_id","user_id","timestamp","target")]
    later = t > validation.FIT_END
    known = np.unique(u[later & (u>0)])
    keep = ~later & ~np.isin(u, known)
    if keep[starts].sum() != 7533:
        raise ValueError("Calibration users overlap the validation waves")
    clusters = np.where(u > 0, u.astype("i8"), -1-f.astype("i8"))
    fold = clusters % 4
    xo, yo, fo, folds = x[keep], y[keep], f[keep], fold[keep]
    arms = arm_columns(names)
    oof = {arm:np.full(len(fo),np.nan,"f4") for arm in ("neural",*arms)}
    for j in range(4):
        hold = folds == j
        base, delta, _, _ = train_pair(xo, yo, fo, ~hold, hold, names, args.threads)
        oof["neural"][hold] = base
        for arm in arms:
            oof[arm][hold] = delta[arm]
    if not all(np.isfinite(arr).all() for arr in oof.values()):
        raise ValueError("Missing buyer-held-out scores")
    trials = [dict(arm="neural",weight=0.,ndcg=float(ndcg(fo,yo,oof["neural"]).mean()))]
    for arm in arms:
        for weight in SHARES[1:]:
            z = (oof["neural"] + weight*oof[arm]).astype("f4")
            trials.append(dict(arm=arm, weight=weight, ndcg=float(ndcg(fo,yo,z).mean())))
    chosen = max(trials, key=lambda a:a["ndcg"])
    base, delta, weights, models = train_pair(x,y,f,keep,np.ones(len(f),bool),names,args.threads)
    val_scores = {"neural":base, **{arm:base+delta[arm] for arm in arms}}
    arm, weight = chosen["arm"], chosen["weight"]
    selected = base.copy() if not weight else (base+weight*delta[arm]).astype("f4")
    selected[keep] = oof["neural"] if not weight else oof["neural"] + weight * oof[arm]
    val_scores["selected"] = selected
    values = {a:ndcg(f,y,s) for a,s in val_scores.items()}
    original = pl.DataFrame({"feed_id":f[starts]}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]), on="feed_id",
        how="left",validate="1:1",maintain_order="left")["issued_swa512"].to_numpy()
    values["issued_swa512"] = original
    waves = {}
    for name, mask in (("early",later & (t<=validation.TUNE_END)),("late",t>validation.TUNE_END)):
        use = mask[starts]
        per_feed = {a:v[use] for a,v in values.items()}
        if (int(use.sum()),int(mask.sum())) != validation.EXPECTED[name] or not np.isfinite(original[use]).all():
            raise ValueError("Incomplete validation wave")
        pairs = [("selected","issued_swa512"), ("selected","neural"), ("sequence","slate"), ("slate","neural")]
        if args.event_counts:
            pairs.extend([("event_total","sequence"), ("event_types","event_total"), ("event_types","sequence")])
        control = "event_types" if args.event_counts else "sequence"
        if getattr(args, "audience_age", None):
            pairs.append(("audience_arrivals",control))
            control = "audience_arrivals"
        if getattr(args, "encoder_dir", None):
            pairs.extend([("encoder_prior",control), ("encoder_history","encoder_prior"), ("encoder_history",control)])
        waves[name] = dict(feeds=int(use.sum()), ndcg={a:float(s.mean()) for a,s in per_feed.items()},
                           paired={a+"_minus_"+b:pool.pair(per_feed[a],per_feed[b],u[starts][use],f[starts][use])
                                   for a,b in pairs})
    meta = json.loads(args.graph.with_suffix(".json").read_text())
    if meta["prediction_sha256"] != pool.digest(args.graph):
        raise ValueError("Graph predictions differ from the checkpoint receipt")
    model_sha = None
    if weight:
        models[arm].save_model(str(args.run/"selected.txt"))
        model_sha = pool.digest(args.run/"selected.txt")
    dst = args.run/"selected-val.parquet"
    frame.select(pool.KEYS).with_columns(pl.Series("score",selected)).write_parquet(dst)
    recipe = dict(trees=ROUNDS, tree_parameters=PARAMS, names=names, base=BASE, base_coef=weights,
                  lightgbm_version=lgb.__version__, oof=trials, selected=chosen, waves=waves,
                  fit_feeds=int(keep[starts].sum()), fit_rows=int(keep.sum()), selection="4 folds by known buyer or anonymous feed",
                  graph_sha=meta["model_sha256"], val_sha=pool.digest(dst), r02_val_sha=pool.digest(args.r02),
                  items_sha=pool.digest(args.items), model_sha=model_sha)
    if args.event_counts:
        recipe["event_counts_sha"] = pool.digest(args.event_counts)
    if getattr(args, "audience_age", None):
        arrival = val_scores["audience_arrivals"].copy()
        arrival[keep] = oof["neural"] + oof["audience_arrivals"]
        path = args.run/"arrival-val.parquet"
        frame.select(pool.KEYS).with_columns(pl.Series("score",arrival)).write_parquet(path)
        recipe.update(age_arm=args.audience_age, age_table_sha=pool.digest(audience_age.OUT/"receipt.json"),
                      arrival_sha=pool.digest(path))
    if getattr(args, "encoder_dir", None):
        receipt = json.loads((args.encoder_dir / "val.json").read_text())
        recipe.update(encoder_sha=receipt["model_sha256"], encoder_val_sha=receipt["prediction_sha256"])
    write_json(args.run/"analysis.json",recipe)
    write_json(args.output,recipe)
    print(chosen, {n:w["ndcg"] for n,w in waves.items()},flush=True)


def predict(args):
    recipe = json.loads((args.run/"analysis.json").read_text())
    if getattr(args, "audience_age", None) != recipe.get("age_arm") or (getattr(args, "audience_age", None) and
            pool.digest(audience_age.OUT/"receipt.json") != recipe["age_table_sha"]):
        raise ValueError("Arrival calendar differs from calibration")
    if bool(getattr(args, "encoder_dir", None)) != ("encoder_sha" in recipe):
        raise ValueError("Trajectory feature configuration differs from calibration")
    if getattr(args, "encoder_dir", None):
        source = json.loads((args.encoder_dir / "test.json").read_text())
        if source["model_sha256"] != recipe["encoder_sha"] or pool.digest(args.encoder_dir / "val.parquet") != recipe["encoder_val_sha"]:
            raise ValueError("Trajectory features differ from the calibrated encoder")
    pool.verify_r02_test(args.r02, recipe["r02_val_sha"])
    meta = json.loads(args.graph.with_suffix(".json").read_text())
    if (meta["model_sha256"] != recipe["graph_sha"] or meta["prediction_sha256"] != pool.digest(args.graph)
            or recipe["items_sha"] != pool.digest(args.items)
            or (pool.digest(args.event_counts) if args.event_counts else None) != recipe.get("event_counts_sha")):
        raise ValueError("Prediction lineage differs from training")
    frame, x, _, names = data(args,"test")
    if names != recipe["names"]:
        raise ValueError("Input columns changed")
    score = (x[:,:len(BASE)]@np.asarray(recipe["base_coef"])).astype("f4")
    selected = recipe["selected"]
    if selected["weight"]:
        model_path = args.run/"selected.txt"
        if pool.digest(model_path) != recipe["model_sha"]:
            raise ValueError("Wrong fitted residual")
        model = lgb.Booster(model_file=str(model_path))
        count = model.num_feature()
        score += selected["weight"]*model.predict(x[:,:count], raw_score=True, num_threads=args.threads).astype("f4")
    tmp = args.output.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",score)),
                     args.raw/"sample_submission.parquet",tmp)
    tmp.replace(args.output)
    sha = pool.digest(args.output)
    write_json(args.output.with_suffix(".json"),dict(sha256=sha,matching_validation_sha=recipe["val_sha"],
               graph_sha=meta["model_sha256"],calibration_sha=pool.digest(args.run/"analysis.json")))
    print(len(score),sha,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--graph",type=Path,required=True)
    p.add_argument("--r02",type=Path)
    p.add_argument("--r02-column")
    p.add_argument("--items",type=Path,default=Path(".cache/target040/item-response/items.parquet"))
    p.add_argument("--event-counts",type=Path,help="Strictly past train-history event totals per evaluation item")
    p.add_argument("--encoder-dir",type=Path,help="Directory of frozen train-only trajectory predictions")
    p.add_argument("--audience-age",choices=audience_age.ARMS)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=3)
    args = p.parse_args()
    if args.r02 is None:
        args.r02 = pool.DEFAULT_R02 if args.action=="fit" else Path(".cache/target040/graph-pool/r02-test.parquet")
    args.r02_column = args.r02_column or ("pretrained" if args.r02==pool.DEFAULT_R02 else "score")
    args.run.mkdir(parents=True,exist_ok=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (train if args.action=="fit" else predict)(args)
