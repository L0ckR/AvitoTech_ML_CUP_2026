"""Check whether observed comparisons between heads of different groups can train a selector."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.intent_switch.teacher import TRAIN, VAL, BOOK, NODES, encode_nodes
from research.semantic_ids_20261118.quantize import load_vectors

HERE = Path(__file__).resolve().parent
SEED = 240623
FIT_END = 1789516800  # September 16, 00:00 UTC
HELD_BEGIN = 1789603200  # next day
COLS = ["item_id","target","pos","category_id","item_id__embedding_idx"]
MAX_GAP = 4


def pair_rows():
    valids=(pl.scan_parquet(str(VAL/"impressions/*.parquet")).select("user_id").unique().collect())["user_id"]
    blocked=valids.filter(valids>0)
    paths=sorted((TRAIN/"impressions").glob("*.parquet"))
    if len(paths)!=16:
        raise ValueError("Unexpected production coverage")
    centers=np.load(BOOK)["first"]
    store=load_vectors(TRAIN)
    chunks=[]
    n_eligible=0
    for path in paths:
        # At least two positives are necessary for any qualifying positive plus a *later* witness.
        ff=(pl.scan_parquet(path).select("feed_id","user_id","timestamp",*COLS)
            .filter((pl.col("user_id")>0) & ~pl.col("user_id").is_in(blocked.implode())
                    & (pl.col("target").list.sum()>=2)).explode(*COLS)
            .with_columns(pl.col("pos").max().over("feed_id").alias("end")))
        ff=(ff.with_columns(pl.when((pl.col("target")==1) & (pl.col("pos")<=pl.col("end")-4))
                           .then(pl.col("pos")).max().over("feed_id").alias("witness"))
            .filter(pl.col("witness").is_not_null())
            .sort("feed_id","pos").collect())
        if not len(ff): continue
        n_eligible+=ff["feed_id"].n_unique()
        ix=ff["item_id__embedding_idx"].to_numpy()
        unique,inv=np.unique(ix[ix>=0],return_inverse=True)
        cats=ff["category_id"].to_numpy().astype(np.int32)
        code=np.full(len(ix),-1,np.int32)
        valid_rows=np.flatnonzero(ix>=0)
        nodes=np.empty(len(unique),np.int32)
        for a in range(0,len(unique),8192):
            selected=unique[a:a+8192]
            nodes[a:a+len(selected)]=encode_nodes(np.zeros(len(selected),int),store[selected],centers)
        code[valid_rows]=nodes[inv]
        node=np.where((code>=0)&(cats>=0)&(cats<NODES//64),64*cats+code,-1)
        tmp=ff.with_columns(pl.Series("node",node)).filter(pl.col("node")>=0)
        heads=(tmp.group_by("feed_id","node",maintain_order=True)
               .agg(pl.col("user_id","timestamp","pos","target","witness").first(),pl.col("target").max().alias("group_has_target"))
               .filter(pl.col("pos")<pl.col("witness")))
        left=heads.select("feed_id","user_id","timestamp","pos","witness","node","target","group_has_target")
        right=heads.select("feed_id","pos","node","target","group_has_target")
        for gap in range(1,5):
            pair=(left.with_columns((pl.col("pos")+gap).alias("other_pos"))
                  .join(right.rename({k:"other_"+k for k in right.columns if k!="feed_id"}),
                        on=["feed_id","other_pos"],how="inner",validate="1:1")
                  .filter((pl.col("target")!=pl.col("other_target")) &
                          ((pl.col("target")==1) | (pl.col("group_has_target")==0)) &
                          ((pl.col("other_target")==1) | (pl.col("other_group_has_target")==0))))
            if len(pair):
                chunks.append(pair.select("feed_id","user_id","timestamp","pos","node","target","other_node",pl.lit(gap).alias("gap")))
    return pl.concat(chunks).sort("feed_id","pos","gap"),n_eligible


def fit_source(a,b,cell,order,y):
    """Symmetric group utilities and pair-specific deviations for observed source comparisons."""
    K=25
    def obj(w):
        score=w[a]-w[b]+order*w[NODES+cell]
        d=expit(score)-y
        loss=np.sum(np.logaddexp(0,score)-y*score)
        grad=np.r_[np.bincount(a,weights=d,minlength=NODES)-np.bincount(b,weights=d,minlength=NODES),
                   np.bincount(cell,weights=order*d,minlength=K)]
        return loss+2.5*(w@w),grad+5.*w
    result=minimize(obj,np.zeros(NODES+K),jac=True,method="L-BFGS-B",options={"maxiter":400})
    if not result.success: raise RuntimeError(result.message)
    w=result.x
    base=w[a]-w[b]+order*w[NODES+cell]
    pair,inv,n=np.unique(a*NODES+b,return_inverse=True,return_counts=True)
    mean=np.bincount(inv,weights=y)/n
    expected=np.bincount(inv,weights=expit(base))/n
    rate=(n*mean+8*expected)/(n+8)
    resid=logit(rate.clip(.005,.995))-logit(expected.clip(.005,.995))
    return w,pair,resid


def source_predict(model,a,b,cell,order):
    w,pair,resid=model
    base=w[a]-w[b]+order*w[NODES+cell]
    key=a*NODES+b
    lookup=np.searchsorted(pair,key).clip(max=len(pair)-1)
    supported=pair[lookup]==key
    return base,base+np.where(supported,resid[lookup],0.),supported


def evaluate_pairs(table):
    # Canonical A=min(node), target=first head clicked after mapping to A.
    a=np.minimum(table["node"].to_numpy(),table["other_node"].to_numpy()).astype(int)
    b=np.maximum(table["node"].to_numpy(),table["other_node"].to_numpy()).astype(int)
    a_first=np.asarray(table["node"])==a
    y=np.where(a_first, table["target"],1-table["target"].to_numpy()).astype(int)
    pos=table["pos"].to_numpy()
    gap=table["gap"].to_numpy()
    u=table["user_id"].to_numpy()
    ts=table["timestamp"].to_numpy()
    day=ts//86400
    bins=np.searchsorted([2,5,10,20],pos)
    cell=(bins*5+gap)
    order=np.where(a_first,1.,-1.)
    # Historical source evaluation split is by both time and user. No randomized label used.
    unique=np.unique(u)
    rng=np.random.default_rng(SEED)
    witness_users=rng.choice(unique,len(unique)//3,replace=False)
    held=(ts>=HELD_BEGIN) & np.isin(u,witness_users)
    fit=(ts<FIT_END) & ~np.isin(u,witness_users)
    pair_id=a*NODES+b
    strata=day*100 + cell
    rng=np.random.default_rng(SEED)
    dir_target=np.asarray(table["target"]).copy()
    for s in np.unique(strata[fit]):
        rows=np.flatnonzero(fit & (strata==s))
        dir_target[rows]=dir_target[rng.permutation(rows)]
    perm_y=np.where(a_first,dir_target,1-dir_target)
    def models(y_fit):
        m=fit_source(a[fit],b[fit],cell[fit],order[fit],y_fit[fit])
        return source_predict(m,a,b,cell,order)
    base,full,seen=models(y)
    _,null,_=models(perm_y)
    metric={}
    for name,mask in (("all",held),("seen_group_pair",held & seen)):
        def ll(z): return np.logaddexp(0,z[mask])-y[mask]*z[mask]
        likelihoods={k:ll(z) for k,z in [("additive_group",base),("head_to_head",full),("shuffled_target",null)]}
        scores={k:float(np.mean(v)) for k,v in likelihoods.items()}
        delta=likelihoods["additive_group"]-likelihoods["head_to_head"]
        confidence=paired_bootstrap(delta,u[mask])
        acc={k:float(np.mean(((z[mask]>0)==y[mask]).astype(float)*np.where(z[mask]==0,0.,1.)+(z[mask]==0)*.5))
                  for k,z in [("additive_group",base),("head_to_head",full),("shuffled_target",null)]}
        metric[name]={"pairs":int(mask.sum()),"users":len(np.unique(u[mask])),"logloss":scores,"accuracy":acc,
                      "logloss_reduction_over_additive":float(delta.mean()),"ci95":confidence["ci95"],
                      "logloss_reduction_over_shuffle":float((likelihoods["shuffled_target"]-likelihoods["head_to_head"]).mean()),
                      "shuffle_ci95":paired_bootstrap(likelihoods["shuffled_target"]-likelihoods["head_to_head"],u[mask])["ci95"]}
    def describe(m):
        t=pl.DataFrame(dict(pair=pair_id[m],user=u[m],target=y[m],order=a_first[m]))
        ag=t.group_by("pair").agg(pl.col("user").n_unique().alias("n"),pl.col("target").n_unique().alias("y"),
                                 pl.col("order").n_unique().alias("o"))
        a_possible=ag.filter((pl.col("n")>=2)&(pl.col("y")==2))
        # Certify both choices were observed under distinct users, regardless of repeated views by the same user.
        users_for=t.group_by("pair","target").agg(pl.col("user").min().alias("lo"),pl.col("user").max().alias("hi"))
        s=users_for.filter(pl.col("target")==1).join(users_for.filter(pl.col("target")==0),on="pair")
        n_dir=int(s.filter((pl.col("lo")!=pl.col("hi_right"))|(pl.col("hi")!=pl.col("lo_right"))).height)
        return {"examples":int(m.sum()),"feeds":len(np.unique(table["feed_id"].to_numpy()[m])),"users":len(np.unique(u[m])),
                "distinct_group_pairs":len(ag),"both_winners_different_users":n_dir,"both_display_orders_and_both_winners":len(a_possible.filter(pl.col("o")==2)),
                "median_lower_head_pos":float(np.median(pos[m]+gap[m]))}
    return {"all":describe(np.ones(len(y),bool)),"fit":describe(fit),"validation":describe(held),"validation_metrics":metric}


def main():
    table,n=pair_rows()
    head_a=pl.min_horizontal("node","other_node").alias("group_a")
    head_b=pl.max_horizontal("node","other_node").alias("group_b")
    total=(table.with_columns(head_a,head_b)
           .with_columns(((pl.col("node")==pl.col("group_a"))==(pl.col("target")==1)).alias("a_wins"))
           .group_by("group_a","group_b")
           .agg(pl.col("user_id").n_unique().alias("source_users"),pl.len().alias("comparisons"),
                pl.col("user_id").filter(pl.col("a_wins")).min().alias("a_min"),
                pl.col("user_id").filter(pl.col("a_wins")).max().alias("a_max"),
                pl.col("user_id").filter(~pl.col("a_wins")).min().alias("b_min"),
                pl.col("user_id").filter(~pl.col("a_wins")).max().alias("b_max"))
           .with_columns(((pl.col("a_min")!=pl.col("b_max"))|(pl.col("a_max")!=pl.col("b_min"))).fill_null(False).alias("both_winners_different_users"))
           .select("group_a","group_b","source_users","comparisons","both_winners_different_users").sort("group_a","group_b"))
    out=Path("/tmp/avito-group-error-budget/production_group_pairs.parquet")
    total.write_parquet(out.with_suffix(".partial"))
    out.with_suffix(".partial").replace(out)
    table.write_parquet(out.parent/"production_duels.parquet")
    metrics=evaluate_pairs(table)
    metrics.update({"shards":16,"feeds_with_later_witness_before_inspecting_pairs":n,"source":"earliest original-position representative of each of two category×SID groups; distance 1–4 and before another observed positive whose own position is at least 4 before end; winner marked, entire competing group unmarked; all known randomized users excluded.",
                    "model":"Fixed symmetric pair-of-groups residual with 8 pseudo-outs above regularized additive group utility and common position advantage by gap and top-position bin. Control keeps earlier-position wins in each day/gap/position bin exactly and shuffles which pair got the win. Fit time before Sep 16, held Sep 17 onwards, disjoint known users."})
    (HERE/"group_duel_support.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    main()
