"""Prediction-powered gradient correction on common top-three proposals."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.production_coverage.full_compare import load_reference

HERE = Path(__file__).resolve().parent
PREP = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
VAL = Path("/tmp/avito-model-plan/real_val")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
MODEL = Path("solution/lightgbm.txt")
FIT_END = 1790110848
FEATURES = (
    *(f"f{i}" for i in range(1, 6)), *(f"f{i}_feed_rank" for i in range(1, 6)),
    "embedding_cosine", "history_cosine_max", "history_cosine_mean", "history_category_id_count",
)
DISCOUNT = 1 / np.log2(np.arange(50) + 2)
CONST_KEYS = ["feed_id", "item_id"]


def ordered_unique(frame, tree):
    # Copies of the same item can occur in train. Select its highest-score row.
    return (frame.with_columns(pl.Series("raw", tree))
            .sort("feed_id", "item_id", "raw", descending=[False, False, True])
            .unique(subset=CONST_KEYS, maintain_order=True)
            .sort(CONST_KEYS))


def pairs(frame, booster, threads):
    raw = booster.predict(frame.select(booster.feature_name()).to_numpy(), raw_score=True, num_threads=threads)
    frame = ordered_unique(frame, raw)
    f, i, raw, cat = (frame[k].to_numpy() for k in ("feed_id","item_id","raw","category_id"))
    ids, starts, widths = np.unique(f, return_index=True, return_counts=True)
    if np.min(widths)<3 or np.max(widths)>50:
        raise ValueError("Invalid short source slate")
    ordered = np.lexsort((i, -raw, f))
    top = ordered[starts[:, None] + np.arange(3)]
    after, first = top[:, 1:], top[:, :1]
    score = raw[top]
    relation = np.stack([score[:, 1:] - score[:, :1], score[:, 1:], np.broadcast_to(score[:, :1], after.shape)], axis=-1)
    numeric = np.nan_to_num(frame.select(FEATURES).to_numpy(), nan=0., posinf=0., neginf=0.)
    tile = np.column_stack((np.log1p(widths), frame["feed_category_count"].to_numpy()[starts]))
    x = np.concatenate((relation,
        numeric[after] - numeric[first],
        (cat[after] == cat[first])[..., None],
        np.broadcast_to(tile[:,None,:], (*after.shape, 2))), axis=-1).astype(np.float64)
    pseudo = expit(raw[after])-expit(raw[first])
    out = {"features":x, "pseudo":pseudo, "ids":ids, "width":widths, "top":i[top]}
    if "target" in frame.columns:
        y = frame["target"].to_numpy()
        pos = np.add.reduceat(y,starts).astype(int)
        if min(pos)==0:
            raise ValueError("Official randomized labels need positive IDCG")
        ideal = np.r_[0.,DISCOUNT.cumsum()][pos]
        out["outcome"] = (y[after]-y[first]) / ideal[:,None]
    return out


def scale_features(x, mean, std):
    data = (x - mean) / std
    return np.concatenate([np.ones((*data.shape[:2], 1)), data.clip(-7,7)],axis=-1)


def logistic(x, soft, reg, shift):
    design = x.reshape(-1,x.shape[-1])
    y = soft.ravel()
    def objective(beta):
        score = design @ beta
        value = np.mean(np.logaddexp(0, score) - y * score)
        value += reg * np.dot(beta,beta) / 2 + shift @ beta
        gradient = design.T @ (expit(score)-y) / len(y) + reg * beta + shift
        return value, gradient
    fitted = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter":70})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"Pair fit failed: {fitted.message}")
    return fitted.x


def density(p, r, pids, rids):
    # Keep an entire feed in one fold, and base the ratio on the joint pair design.
    a,b = (v.reshape(len(v), 1, -1) for v in (p,r))
    x = np.concatenate((a,b),axis=0)
    y = np.r_[np.zeros(len(a)),np.ones(len(b))]
    folds = np.r_[pids,rids] % 3
    ratio = np.empty(len(a))
    probabilities = np.empty(len(y))
    for k in range(3):
        train, test = folds!=k, folds==k
        n_r, n_p = int(y[train].sum()), int(train.sum()-y[train].sum())
        beta = logistic(x[train], y[train], .005, np.zeros(x.shape[-1]))
        logits = (x[test] @ beta).ravel()
        probabilities[test] = expit(logits)
        test_p = np.flatnonzero(test) < len(a)
        ratio[np.flatnonzero(test)[test_p]] = np.minimum(np.exp(logits[test_p])*n_p/n_r,10.)
    weights = ratio / ratio.sum()
    domain_loss = -np.mean(y*np.log(probabilities.clip(1e-10,1))+(1-y)*np.log((1-probabilities).clip(1e-10,1)))
    return weights, float(domain_loss)


def moments(x, y):
    return np.mean(x * y[...,None],axis=1)


def permuted(data, seed):
    rng = np.random.default_rng(seed)
    out = data["pseudo"].copy()
    bands = (data["width"]-1)//10
    for width in np.unique(bands):
        rows = np.flatnonzero(bands==width)
        out[rows] = out[rng.permutation(rows)]
    return out


def evaluate(hold, reference, x, variants):
    baseline, meta, _, base_ndcg, incumbent, _ = reference
    feed,item,y,rank = (baseline[k].to_numpy() for k in ("feed_id","item_id","target","score"))
    ids, starts,widths = np.unique(feed,return_index=True,return_counts=True)
    keep = np.flatnonzero(widths<=50)
    np.testing.assert_array_equal(ids[keep],hold["ids"])
    ycount = np.add.reduceat(y,starts)
    scores = {}
    swaps = {}
    for name,beta in variants.items():
        utility = np.column_stack((np.zeros(len(x)),x @ beta))
        delta = np.zeros(len(ids))
        mutated = rank.copy()
        nswapped = np.zeros(len(ids),dtype=np.bool_)
        for j,n in enumerate(keep):
            start = starts[n]
            b = slice(start,start+widths[n])
            order = np.searchsorted(item[b],hold["top"][j])
            np.testing.assert_array_equal(item[b][order],hold["top"][j])
            top_rank = rank[b][order]
            is_first = top_rank == widths[n]
            if not is_first.any():
                continue
            first = int(np.flatnonzero(is_first)[0])
            gain = (2*expit(utility[j]-utility[j,first])-1)*(1-DISCOUNT[(widths[n]-top_rank).astype(int)])
            selected = int(np.argmax(gain))
            if gain[selected] <= 0:
                continue
            candidate_rank = widths[n]-int(top_rank[selected])
            delta[n] = (int(y[b][order[selected]])-int(y[b][order[first]])) * (1-DISCOUNT[candidate_rank]) / DISCOUNT[:ycount[n]].sum()
            a,c = start+order[first],start+order[selected]
            mutated[a],mutated[c] = rank[c],rank[a]
            nswapped[n] = True
        np.testing.assert_allclose(per_feed_ndcg(feed,y,mutated)[1],base_ndcg+delta,atol=1e-12,rtol=0)
        scores[name] = incumbent + delta
        swaps[name] = nswapped
    compare = {"sid":incumbent,**scores}
    output = {}
    early = meta["tuning"].to_numpy()
    for wave, take in (("early",early),("late",~early)):
        for name,r in (("all",take),("short",take & (widths<=50))):
            clusters=meta["user_cluster"].to_numpy()[r]
            output[f"{wave}_{name}"] = {
                "feeds":int(r.sum()),
                "gain":{f"{a}_vs_{b}":paired_bootstrap((compare[a]-compare[b])[r],clusters)
                        for a,b in [("ppi","sid"),("ordinary","sid"),("placebo","sid"),("ppi","ordinary"),("ppi","placebo")]},
                "swaps":{key:int(v[r].sum()) for key,v in swaps.items()},
            }
    return output


def run(threads, signed):
    booster = lgb.Booster(model_file=str(MODEL))
    cols = ["feed_id","item_id","user_id","timestamp",*booster.feature_name()]
    val_paths=sorted((PREP/"val").glob("*.parquet"))
    val = pl.scan_parquet(val_paths)
    protected=val.filter(pl.col("user_id")>0).select("user_id").unique().collect()["user_id"].implode()
    held_users=val.filter((pl.col("timestamp")>FIT_END)&(pl.col("user_id")>0)).select("user_id").unique().collect()["user_id"].implode()
    fit=val.filter((pl.col("feed_size")<=50)&(pl.col("timestamp")<=FIT_END)&~pl.col("user_id").is_in(held_users)).select(*cols,"target").collect()
    files = sorted((PREP/"train").glob("*.parquet"))[::4]
    if len(files)!=16:
        raise ValueError("Expected sixteen source shards")
    early_p=pl.scan_parquet(files).filter((pl.col("feed_size")<=50)&~pl.col("user_id").is_in(protected)).select(cols).collect()
    if early_p["timestamp"].max()>=fit["timestamp"].min():
        raise ValueError("Source must precede target fit")
    p,r = (pairs(v,booster,threads) for v in (early_p,fit))
    del early_p
    mean = r["features"].mean((0,1))
    std = np.maximum(r["features"].std((0,1)),1e-6)
    p_x,r_x = (scale_features(v["features"],mean,std) for v in (p,r))
    weights,source_loss = density(p_x,r_x,p["ids"],r["ids"])
    n_eff = float(1/np.dot(weights,weights))
    projected = moments(r_x,r["pseudo"])
    boost_delta = projected.mean(0) - weights @ moments(p_x,p["pseudo"])
    y = (1+r["outcome"])/2
    z = np.zeros(r_x.shape[-1])
    ordinary = logistic(r_x,y,.01,z)
    g = moments(r_x,expit(r_x @ ordinary)-y)
    h = -0.5 * projected
    g -= g.mean(0)
    h -= h.mean(0)
    raw_coefficient = float(np.sum(g*h) / np.sum(h*h) / (1+len(g)/n_eff))
    coefficient = float(np.clip(raw_coefficient,-1 if signed else 0,1))
    shuffled = moments(r_x,permuted(r,666)).mean(0)-weights @ moments(p_x,permuted(p,42))
    variants = {"ordinary":ordinary, "ppi":logistic(r_x,y,.01,.5*coefficient*boost_delta),
                "placebo":logistic(r_x,y,.01,.5*coefficient*shuffled)}
    ref=load_reference(VAL,R02,SID)
    held=val.filter((pl.col("feed_size")<=50)&(pl.col("timestamp")>FIT_END)).select(cols).collect()
    hold=pairs(held,booster,threads)
    b,c=p_x.mean(1),r_x.mean(1)
    balance={"unweighted_max":float(np.max(np.abs(b.mean(0)-c.mean(0)))),
             "weighted_max":float(np.max(np.abs(weights@b-c.mean(0)))),
             "teacher_moment_difference_l2":float(np.linalg.norm(boost_delta)),
             "teacher_moment_sampling_error_l2":float(np.linalg.norm(projected.std(0)/np.sqrt(len(g))))}
    return {"model_sha256":digest(MODEL),"protocol_sha256":digest(HERE/"protocol.json"),
            "fit_feeds":len(r_x), "source_feeds":len(p_x),"source_shards":[f.name for f in files],"source_ess":n_eff,
            "coefficient":coefficient,"raw_coefficient":raw_coefficient,"signed_sensitivity":signed,"domain_log_loss":source_loss,
            "balance":balance,"l2_beta_change":float(np.linalg.norm(variants["ppi"]-ordinary)),
            "validation":evaluate(hold,ref,scale_features(hold["features"],mean,std),variants)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--signed-sensitivity",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.threads,args.signed_sensitivity)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
