"""Fit production group duels and translate their logits into constrained full-feed orders."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from experiments.target_039.group_error_budget.inputs import DEFAULT as GROUPS, UNKNOWN_CATEGORY
from experiments.target_039.group_error_budget.group_duel_support import FIT_END, HELD_BEGIN, SEED as SPLIT_SEED
from experiments.target_039.intent_switch.train import CANDIDATES, OOF, baseline_features, fit_loss

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-personal-group-choice")
KEYS = ["feed_id","item_id"]
INPUT = {"signal":"own", "swap":"swap", "no_history":None}
ARMS = [*INPUT, "own_on_swap"]
N_GROUPS = UNKNOWN_CATEGORY+1
NUM_TREES = 96
PARAMS = dict(objective="binary", verbosity=-1, num_threads=3, deterministic=True,
              force_col_wise=True, learning_rate=.04, max_depth=3, num_leaves=8,
              min_data_in_leaf=120, lambda_l2=2., max_bin=63, seed=724)


def position_cells(frame):
    left,right = (frame[k].to_numpy().astype(int) for k in ("rank_a","rank_b"))
    gap = np.abs(left-right)
    if np.any((gap<1)|(gap>4)):
        raise ValueError("Expected original, nearby production positions")
    cells = 5*np.searchsorted([2,5,10,20],np.minimum(left,right)) + gap
    return cells, np.sign(right-left).astype(float)


def group_prior(source):
    a,b,y = (source[k].to_numpy() for k in ["group_a","group_b","target_a"])
    cell, direction = position_cells(source)
    def loss(coef):
        z = coef[a]-coef[b]+direction*coef[N_GROUPS+cell]
        diff = expit(z)-y
        grad = np.r_[np.bincount(a,weights=diff,minlength=N_GROUPS)-np.bincount(b,weights=diff,minlength=N_GROUPS),
                     np.bincount(cell,weights=direction*diff,minlength=25)]
        return np.sum(np.logaddexp(0.,z)-y*z)+2.5*(coef@coef), grad+5.*coef
    result = minimize(loss,np.zeros(N_GROUPS+25),jac=True,method="L-BFGS-B",options={"maxiter":400})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def source_offset(frame, weights, production):
    a,b = (frame[k].to_numpy() for k in ["group_a","group_b"])
    logit = weights[a]-weights[b]
    if production:
        cells, direction = position_cells(frame)
        logit += direction*weights[N_GROUPS+cells]
    return logit


def design(frame, hist):
    columns = sorted(k for k in frame.columns if k.startswith("common_"))
    if hist:
        columns += sorted(k for k in frame.columns if k.startswith(hist+"_"))
    if not columns or (hist and not any(k.startswith(hist+"_") for k in columns)):
        raise ValueError("Missing duel inputs")
    signed = np.column_stack([frame.select(columns).to_numpy(),
                              np.log1p(frame["size_a"].to_numpy())-np.log1p(frame["size_b"].to_numpy())])
    same_cat = (frame["group_a"].to_numpy()//64 == frame["group_b"].to_numpy()//64).astype(float)
    x_ab = np.column_stack([signed,same_cat]).astype(np.float32)
    x_ba = np.column_stack([-signed,same_cat]).astype(np.float32)
    if not np.isfinite(x_ab).all():
        raise ValueError("Missing features in pair")
    return x_ab,x_ba


def source_models(source):
    if not (source["group_a"]<source["group_b"]).all() or not source["target_a"].is_in([0,1]).all():
        raise ValueError("Wrong pair orientation or source label")
    prior = group_prior(source)
    offset = source_offset(source,prior,True)
    y = source["target_a"].to_numpy()
    models = {}
    for arm,prefix in INPUT.items():
        ab,ba = design(source,prefix)
        dataset = lgb.Dataset(np.concatenate([ab,ba]),label=np.r_[y,1-y],
                              init_score=np.r_[offset,-offset])
        models[arm] = lgb.train(PARAMS,dataset,num_boost_round=NUM_TREES)
    return prior,models


def persist_models(source, prior, models, coef, strengths, directory):
    directory.mkdir(exist_ok=True,parents=True)
    manifest = {"group_prior":"group_and_position.npy","anchor":coef.tolist(),"strengths":strengths,
                "fixed_strength":.25,"num_groups":N_GROUPS,"arms":{}}
    np.save(directory/manifest["group_prior"],prior,allow_pickle=False)
    for arm,prefix in INPUT.items():
        cols = sorted(k for k in source.columns if k.startswith("common_"))
        if prefix:
            cols += sorted(k for k in source.columns if k.startswith(prefix+"_"))
        cols += ["log1p_size_a_minus_log1p_size_b","same_category"]
        name = arm+".txt"
        models[arm].save_model(str(directory/name))
        manifest["arms"][arm] = {"booster":name,"columns":cols}
    weights = [manifest["group_prior"],*(v["booster"] for v in manifest["arms"].values())]
    manifest["sha256"] = {name:digest(directory/name) for name in weights}
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


def load_models(directory=HERE/"models"):
    """Load native boosters, group/position terms and fitted r02 calibration."""
    manifest = json.loads((directory/"manifest.json").read_text())
    if any(digest(directory/k)!=v for k,v in manifest["sha256"].items()):
        raise ValueError("Saved model checksum mismatch")
    prior = np.load(directory/manifest["group_prior"],allow_pickle=False)
    models = {k:lgb.Booster(model_file=str(directory/v["booster"])) for k,v in manifest["arms"].items()}
    return prior,models,np.asarray(manifest["anchor"]),manifest["strengths"]


def pair_logits(frame, prior, models, production=False):
    offset = source_offset(frame,prior,production)
    out = {}
    for arm in ARMS:
        model = models["signal" if arm=="own_on_swap" else arm]
        prefix = "swap" if arm=="own_on_swap" else INPUT[arm]
        ab,ba = design(frame,prefix)
        correction = (model.predict(ab,raw_score=True,num_threads=3) -
                      model.predict(ba,raw_score=True,num_threads=3)) * .5
        out[arm] = offset+correction
    return out


def production_check(source):
    ts,user=source["timestamp"].to_numpy(),source["user_id"].to_numpy()
    users = np.unique(user)
    rng = np.random.default_rng(SPLIT_SEED)
    witness = rng.choice(users,len(users)//3,replace=False)
    train = source.filter((ts<FIT_END)&~np.isin(user,witness))
    test = source.filter((ts>=HELD_BEGIN)&np.isin(user,witness))
    estimates = pair_logits(test,*source_models(train),production=True)
    y = test["target_a"].to_numpy()
    out = {"train_pairs":len(train),"test_pairs":len(test),"test_users":test["user_id"].n_unique()}
    for arm,z in estimates.items():
        acc = (z>0)==y
        out[arm] = {"logloss":float((np.logaddexp(0.,z)-y*z).mean()),
                    "accuracy":float(np.where(z==0,.5,acc).mean())}
    return out


def group_utility(pairs, scores):
    original = pairs.select("feed_id","group_a","group_b").with_columns(*[pl.Series(k,v) for k,v in scores.items()])
    return (pl.concat([original.select("feed_id",pl.col("group_a").alias("group_key"),*ARMS),
                       original.select("feed_id",pl.col("group_b").alias("group_key"),
                                       *[(-pl.col(k)).alias(k) for k in ARMS])])
            .group_by("feed_id","group_key").agg(pl.col(ARMS).mean(),pl.len().alias("opponents")))


def rosters(pairs, scores):
    source = pl.read_parquet(GROUPS).sort("feed_id","rank")
    group_heads = (source.group_by("feed_id","group_key").agg(pl.col("rank").min())
                   .filter(pl.col("rank").rank("ordinal").over("feed_id") <= 5))
    first_five = group_heads.with_columns((pl.len().over("feed_id")-1).alias("wanted"))
    util = first_five.join(group_utility(pairs,scores),on=["feed_id","group_key"],how="left",validate="1:1")
    if util.filter(pl.col("wanted")!=pl.col("opponents").fill_null(0)).height:
        raise ValueError("Incomplete round-robin group comparisons")
    want_pairs = util["wanted"].cast(pl.Int64).sum()//2
    if len(pairs)!=want_pairs or pairs.select(pl.struct("feed_id","group_a","group_b").n_unique()).item()!=len(pairs):
        raise ValueError("Unexpected first-five pair universe")
    # Single-group lists are eligible slots but have no off-diagonal comparisons and receive no correction.
    util = util.with_columns(pl.lit(True).alias("movable"),pl.col(ARMS).fill_null(0.))
    frame = (source.join(util.select("feed_id","group_key","movable",*ARMS),on=["feed_id","group_key"],
                         how="left",validate="m:1",maintain_order="left")
             .with_columns(pl.col(ARMS).fill_null(0.),pl.col("movable").fill_null(False),
                           pl.len().over("feed_id").alias("feed_size")))
    target = pl.scan_parquet(CANDIDATES).filter(pl.col("wave")==0).select(*KEYS,"target").collect()
    folds = pl.read_parquet(OOF/"folds.parquet").select(pl.col("feed_id").cast(pl.Int64),"fold","user_group")
    fit = (frame.filter(pl.col("wave")==0).join(target,on=KEYS,how="left",validate="1:1",maintain_order="left")
           .join(folds,on="feed_id",how="left",validate="m:1",maintain_order="left"))
    if len(fit)!=726714 or fit.null_count().to_numpy().any() or not fit["target"].is_in([0,1]).all():
        raise ValueError("Missing early fit labels or folds")
    if fit.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max()!=1:
        raise ValueError("Cross-fold user overlap")
    return fit,frame.filter(pl.col("wave")>0)


def fit_strength(frame, anchor, arm):
    y = frame["target"].to_numpy().astype(float)
    active = frame["movable"].to_numpy()
    feeds = frame["feed_id"].to_numpy()
    _, first = np.unique(feeds,return_index=True)
    _, starts, lengths = np.unique(feeds[active],return_index=True,return_counts=True)
    count = np.add.reduceat(y,first).astype(int)
    ideal = np.r_[0.,np.cumsum(1/np.log2(2+np.arange(count.max())))][count]
    if np.min(ideal)<=0 or len(starts)!=len(first):
        raise ValueError("Missing positives or group slots")
    labels = y[active]/np.repeat(ideal,lengths)
    weight = np.add.reduceat(labels,starts)
    total = weight.sum()
    x = frame[arm].to_numpy()[active]
    base = anchor[active]
    def loss(b):
        z = base+b[0]*x
        peaks = np.maximum.reduceat(z,starts)
        ex = np.exp(z-np.repeat(peaks,lengths))
        sums = np.add.reduceat(ex,starts)
        val = (weight @ (peaks+np.log(sums)) - labels @ z)/total
        grad = ((ex*np.repeat(weight/sums,lengths)-labels)@x)/total
        return val + .005*b[0]**2, np.array([grad+.01*b[0]])
    result = minimize(loss,[0.],jac=True,method="L-BFGS-B",bounds=[(0.,None)],
                      options={"ftol":1e-13,"gtol":1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x[0])


def learn_calibration(frame):
    design = baseline_features(frame)
    coef = fit_loss(design,np.zeros(len(frame)),frame,.0001,[(1e-6,None)]*design.shape[1])
    anchored = design @ coef
    strengths = {arm:fit_strength(frame,anchored,arm) for arm in INPUT}
    strengths["own_on_swap"] = strengths["signal"]
    return coef,strengths


def order(frame, coef, strengths):
    # Rows are sorted by feed and original rank. Candidate-specific r02 anchor is strictly monotone.
    feed = frame["feed_id"].to_numpy()
    rank = frame["rank"].to_numpy().astype(np.int32)
    move = frame["movable"].to_numpy()
    src = np.flatnonzero(move)
    base = baseline_features(frame) @ coef
    estimates = {}
    for arm,k in strengths.items():
        masked_scores = (base+frame[arm].to_numpy()*k)[move]
        reorder = src[np.lexsort((rank[move],-masked_scores,feed[move]))]
        np.testing.assert_array_equal(feed[reorder],feed[src])
        result = rank.copy()
        result[reorder] = rank[src]
        estimates[arm] = -result
    return estimates


def main():
    source = pl.read_parquet(WORK/"production.parquet")
    randomized = pl.read_parquet(WORK/"randomized.parquet")
    if not (source["wave"]==-1).all() or "target_a" in randomized or not (randomized["group_a"]<randomized["group_b"]).all():
        raise ValueError("Unexpected split or unblinded randomized features")
    report = {"params":PARAMS,"trees":NUM_TREES,"production_check":production_check(source)}
    print("Historical source",json.dumps(report["production_check"]),flush=True)
    final_models = source_models(source)
    pair_scores = pair_logits(randomized,*final_models)
    fit,held = rosters(randomized,pair_scores)
    if held.height!=662210 or held["feed_id"].n_unique()!=6880:
        raise ValueError("Expected exact held universe")
    oof = {arm:np.empty(len(fit),np.int32) for arm in ARMS}
    fold = fit["fold"].to_numpy()
    for k in (0,1,2):
        sample = fit.filter(fold==k)
        estimated = order(sample,*learn_calibration(fit.filter(fold!=k)))
        for arm in ARMS:
            oof[arm][fold==k] = estimated[arm]
    train_nb = per_feed_ndcg(fit["feed_id"].to_numpy(),fit["target"].to_numpy(),-fit["rank"].to_numpy().astype(int))[1]
    report["oof_ndcg_delta_to_r02"] = {
        arm:float((per_feed_ndcg(fit["feed_id"].to_numpy(),fit["target"].to_numpy(),z)[1]-train_nb).mean())
        for arm,z in oof.items()}
    coef, strengths = learn_calibration(fit)
    final = order(held,coef,strengths)
    fixed = order(held,coef,{"signal":.25,"swap":.25})
    final.update({k+"_fixed":v for k,v in fixed.items()})
    persist_models(source,*final_models,coef,strengths,HERE/"models")
    saved_prior,saved_boosters,saved_coef,saved_strengths = load_models(HERE/"models")
    # Exact logits on all randomized pairs imply the same group utilities. Also replay the final merge.
    restored_scores = pair_logits(randomized,saved_prior,saved_boosters)
    for arm in ARMS:
        np.testing.assert_array_equal(restored_scores[arm],pair_scores[arm])
    restored = order(held,saved_coef,saved_strengths)
    restored_fixed = order(held,saved_coef,{"signal":.25,"swap":.25})
    for k,v in final.items():
        replay = restored_fixed[k.removesuffix("_fixed")] if k.endswith("_fixed") else restored[k]
        np.testing.assert_array_equal(replay,v)
    out = held.select(*KEYS,pl.col("rank").alias("r02_rank")).with_columns(*[pl.Series(k,v) for k,v in final.items()])
    pred_path = WORK/"predictions.parquet"
    stage = pred_path.with_suffix(".partial")
    out.write_parquet(stage,compression="zstd")
    stage.replace(pred_path)
    report.update({"fit_feeds":fit["feed_id"].n_unique(),"source_duels":len(source),
                   "source_users":source["user_id"].n_unique(),"anchors":coef.tolist(),"strength":strengths,
                   "fixed_strength_sensitivity":.25,
                   "reloaded_logits_and_orders_verified":True,"model_manifest_sha256":digest(HERE/"models/manifest.json"),
                   "feature_schemas":{"history":sorted(k[4:] for k in source.columns if k.startswith("own_")),
                                      "common":sorted(k for k in source.columns if k.startswith("common_"))},
                   "sha256":{k:digest(WORK/(k+".parquet")) for k in ["production","randomized","predictions"]}})
    (HERE/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Frozen calibrated predictions",json.dumps(strengths),report["sha256"]["predictions"],flush=True)


if __name__=="__main__":
    main()
