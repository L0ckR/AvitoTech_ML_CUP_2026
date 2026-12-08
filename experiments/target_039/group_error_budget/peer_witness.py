"""Fit-only check of agreement about a semantic group across *other* listing IDs."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.intent_switch.train import baseline_features, fit_loss
from experiments.target_039.learner.fit import OOF
from experiments.target_039.old_interest_tenth.features import CANDIDATES

HERE = Path(__file__).resolve().parent
GROUPS = Path("/tmp/avito-group-error-budget/groups.parquet")
KEYS = ["feed_id","item_id"]
SEED = 20261120


def assemble():
    cols = ["feed_id","item_id","category_id","wave","rank","feed_size","target",
            "catboost_rank","lightgbm_rank","production_rank"]
    base = pl.scan_parquet(CANDIDATES).filter(pl.col("wave")==0).select(cols).collect()
    groups = pl.scan_parquet(GROUPS).filter(pl.col("wave")==0).collect()
    keys = KEYS + ["wave","category_id","rank"]
    frame = (base.join(groups.select(*keys,"group_key"),on=keys,how="left",validate="1:1")
             .join(pl.read_parquet(OOF/"folds.parquet").select(pl.col("feed_id").cast(pl.Int64),
                       "fold","user_group"),on="feed_id",how="left",validate="m:1").sort(KEYS))
    if frame.null_count().to_numpy().any() or frame.height != 726714 or frame["feed_id"].n_unique()!=7533:
        raise ValueError("Unmatched fit-only data")
    return frame


def shuffled(strata, keep):
    rng = np.random.default_rng(SEED)
    # Rotate independently in each feed × category × r02 rank quartile; only peer IDs may move.
    rows = rng.permutation(np.flatnonzero(keep))
    rows = rows[np.argsort(strata[rows],kind="stable")]
    start = np.r_[0,np.flatnonzero(np.diff(strata[rows]))+1]
    last = np.r_[start[1:]-1,len(rows)-1]
    donor = np.arange(len(keep))
    successor = np.roll(rows,-1)
    successor[last] = rows[start]
    donor[rows] = successor
    return donor


def group_array(frame):
    feed, item, rank, size, cat, node = (frame[k].to_numpy().astype(np.int64) for k in
        ("feed_id","item_id","rank","feed_size","category_id","group_key"))
    _, g, n = np.unique(feed*4000+node,return_inverse=True,return_counts=True)
    ng = len(n)
    headpos = np.full(ng,rank.max()+1)
    np.minimum.at(headpos,g,rank)
    keep = rank!=headpos[g]
    leaders = np.empty(ng,int)
    leaders[g[~keep]] = np.flatnonzero(~keep)
    pg = np.rint(frame["production_rank"].to_numpy()*size).astype(int)
    prod_rank = size + 1 - pg
    boost_score = (frame["catboost_rank"].to_numpy().astype(float) + frame["lightgbm_rank"].to_numpy())/2
    boost_rank = size + 1 - ordinal(feed,item,boost_score).astype(int)
    # Disagreement at source rank 1 matters more than rank 101; lower ranks keep a smooth contribution.
    r, p, b = [1 / np.sqrt(v) for v in (rank,prod_rank,boost_rank)]
    def total(w): return np.bincount(g,weights=w,minlength=ng)
    def biggest(w):
        best = np.zeros(ng)
        np.maximum.at(best,g,w)
        return best
    def only_peers(x): return np.where(keep,x,0.)
    common = np.column_stack([np.log1p(n),r[leaders],total(r)/np.sqrt(n),
                              biggest(only_peers(r)),p[leaders],b[leaders]])
    def peer_info(a,b):
        a, b = only_peers(a), only_peers(b)
        top_a,top_b = biggest(a), biggest(b)
        # Max over ordered pairs i!=j of production(i)*boost(j). Ties between winners are allowed.
        best_b_row = np.full(ng,-1)
        by_g = np.lexsort((item,-b,g))
        starts = np.r_[0,np.flatnonzero(np.diff(g[by_g]))+1]
        best_b_row[g[by_g[starts]]] = by_g[starts]
        alt_b = biggest(np.where(np.arange(len(g)) != best_b_row[g],b,0.))
        other_b = np.where(np.arange(len(g))==best_b_row[g],alt_b[g],top_b[g])
        distinct = biggest(a*other_b)
        return np.column_stack([top_a,top_b,total(a)/np.sqrt(n),total(b)/np.sqrt(n),
                                biggest(a*b),distinct])
    strat = (feed*60+cat)*4 + 4*(rank-1)//size
    src = shuffled(strat,keep)
    ret = {"head_only":common,"real_peers":np.column_stack([common,peer_info(p,b)]),
           "matched_peers":np.column_stack([common,peer_info(p[src],b[src])])}
    if not np.all(strat==strat[src]) or not np.array_equal(src[~keep],np.flatnonzero(~keep)):
        raise ValueError("Bad donor mapping")
    info = {"candidate_count":len(g),"feed_groups":ng,"multilisting_groups":int((n>1).sum()),
            "rows_in_multilisting_groups":int((n[n>1]).sum()),"nonhead_rows":int(keep.sum()),
            "switched_donor_id_fraction":float((src[keep]!=np.where(keep)[0]).mean()),
            "cross_group_donor_fraction":float((g[src[keep]]!=g[keep]).mean()),
            "joint_placebo":"Production and boost scores move together among nonhead IDs within feed, category and r02 rank quartile; head scores, r02, and group sizes are fixed."}
    return g,ret,info


def run():
    frame = assemble()
    group,arrays,info=group_array(frame)
    feed,item,y,fold,user,rank=(frame[k].to_numpy() for k in (*KEYS,"target","fold","user_group","rank"))
    _,starts=np.unique(feed,return_index=True)
    ndcg0 = per_feed_ndcg(feed,y,-rank.astype(float))[1]
    ndcgs = {"r02":ndcg0}
    base_x = baseline_features(frame)
    score={arm:np.full(len(y),np.nan) for arm in arrays}
    for k in range(3):
        a=fold!=k;b=~a
        fit=frame.filter(a)
        if np.any(np.isin(user[a],np.unique(user[b]))):
            raise ValueError("User crosses validation")
        coef=fit_loss(base_x[a],np.zeros(a.sum()),fit,.0001,[(1.e-6,None)]*3)
        anchor=base_x@coef
        for arm,values in arrays.items():
            x=values[group[a]]
            center,scale=x.mean(0),x.std(0).clip(min=.1)
            standardized=((values-center)/scale).clip(-6.,6.)
            w=fit_loss(standardized[group[a]],anchor[a],fit,.01)
            score[arm][b]=anchor[b]+(standardized@w)[group[b]]
    # Scores only translate a whole group. Check realized within-group permutations explicitly.
    for arm,s in score.items():
        if not np.isfinite(s).all():
            raise ValueError("Incomplete OOF predictions")
        order = ordinal(feed,item,s)
        local = np.lexsort((rank,group))
        same = np.diff(group[local]) == 0
        if np.any(np.diff(order[local])[same] >= 0):
            raise ValueError("Within-group order changed")
        ndcgs[arm]=per_feed_ndcg(feed,y,order)[1]
    contrasts = {}
    for arm in ("r02","head_only","matched_peers"):
        delta = ndcgs["real_peers"]-ndcgs[arm]
        paired=paired_bootstrap(delta,user[starts])
        contrasts[arm]={"mean":float(delta.mean()),"ci95":paired["ci95"],"by_fold":[float(delta[fold[starts]==k].mean()) for k in range(3)],
                        "oracle_two_orders":float(np.maximum(delta,0.).mean())}
    folds=frame.select("feed_id","fold","user_group").unique().sort("feed_id")
    folds.hstack(pl.DataFrame(ndcgs)).write_parquet(HERE/"peer_witness_per_feed.parquet")
    out={**info,"holdout_used":False,"source_sha256":digest(CANDIDATES),"groups_sha256":digest(GROUPS),
         "folds":3, "ndcg":{arm:float(z.mean()) for arm,z in ndcgs.items()},"real_minus":contrasts}
    (HERE/"peer_witness_fit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    run()
