"""Direct fit-only transfer test for production group-head comparisons."""
import itertools
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.group_error_budget.duel_overlap import HERE, WORK
from experiments.target_039.group_error_budget.group_duel_support import fit_source,source_predict,NODES,SEED
from experiments.target_039.intent_switch.train import CANDIDATES,OOF


def randomized_pairs():
    fields=["feed_id","item_id","rank","target","feed_size"]
    fit=pl.scan_parquet(CANDIDATES).filter(pl.col("wave")==0).select(fields).collect()
    if len(fit)!=726714 or not fit["target"].is_in([0,1]).all(): raise ValueError("wrong fit roster")
    group=(pl.scan_parquet(WORK/"groups.parquet").filter(pl.col("wave")==0).select("feed_id","item_id","rank","group_key").collect())
    folds=pl.read_parquet(OOF/"folds.parquet").select(pl.col("feed_id").cast(pl.Int64),"fold","user_group")
    f=(fit.join(group,on=["feed_id","item_id","rank"],how="left",validate="1:1")
       .sort("feed_id","rank").group_by("feed_id","group_key")
       .agg(pl.col("target").first().alias("head_y"),pl.col("rank","feed_size").first(),
            pl.col("target").max().alias("group_y"),pl.len().alias("group_n"))
       .join(folds,on="feed_id",how="inner",validate="m:1").sort("feed_id","rank"))
    if f.null_count().to_numpy().any() or f["feed_id"].n_unique()!=7533: raise ValueError("Missing groups")
    cols=["group_key","rank","head_y","group_y","group_n"]
    meta=["feed_id","feed_size","fold","user_group"]
    v=f.select(cols).to_numpy().astype(int)
    rows=[]
    _,starts,num=np.unique(f["feed_id"],return_index=True,return_counts=True)
    metas=f.select(meta).to_numpy()
    for i,n in zip(starts,num,strict=True):
        for left,right in itertools.combinations(v[i:i+min(n,5)],2):
            if left[0]>=NODES or right[0]>=NODES: continue
            if not ((left[2] and not right[3]) or (right[2] and not left[3])): continue
            a,b=(left,right) if left[0]<right[0] else (right,left)
            rows.append([*metas[i],a[0],b[0],a[1],b[1],a[4],b[4],a[2]])
    return np.asarray(rows).astype(int).T


def logistic_oof(x,y,fold):
    z=np.empty(len(y))
    for k in range(3):
        m=fold!=k
        scale=np.sqrt(np.mean(x[m]**2,axis=0)).clip(.1,None)
        tr=x[m]/scale
        # Odd, symmetric score, independent of lexical ID ordering.
        def obj(w):
            s=tr@w
            return np.mean(np.logaddexp(0.,s)-y[m]*s)+.001*(w@w)/2, tr.T@(expit(s)-y[m])/m.sum()+.001*w
        solved=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
        if not solved.success: raise ValueError(solved.message)
        z[~m]=(x[~m]/scale)@solved.x
    return z


def main():
    prod=pl.read_parquet(WORK/"production_duels.parquet")
    node,other,pos,gap,dir_y,ts=(prod[k].to_numpy() for k in ["node","other_node","pos","gap","target","timestamp"])
    left=node<other
    a,b=np.minimum(node,other),np.maximum(node,other)
    y=np.where(left,dir_y,1-dir_y)
    order=np.where(left,1.,-1.)
    cell=np.searchsorted([2,5,10,20],pos)*5+gap
    strata=100*(ts//86400)+cell
    rng=np.random.default_rng(SEED)
    shuffled=dir_y.copy()
    for s in np.unique(strata):
        rows=np.flatnonzero(strata==s)
        shuffled[rows]=dir_y[rng.permutation(rows)]
    shuf_y=np.where(left,shuffled,1-shuffled)
    true_model=fit_source(a,b,cell,order,y)
    null_model=fit_source(a,b,cell,order,shuf_y)
    feed,size,fold,user,a,b,rank_a,rank_b,n_a,n_b,target=randomized_pairs()
    zero_int=np.zeros(len(a),int)
    additive,duel,seen=source_predict(true_model,a,b,zero_int,zero_int)
    _,sham,_=source_predict(null_model,a,b,zero_int,zero_int)
    logrank=np.log(rank_b)-np.log(rank_a)
    base_x=np.column_stack([logrank,(rank_b-rank_a)/size,np.log(n_a)-np.log(n_b)])
    predictions={"r02":logrank,"true_additive":additive,"true_duel":duel,"shuffled":sham}
    stack={"r02_and_sizes":base_x,"plus_true_duel":np.column_stack([base_x,duel]),
           "plus_shuffled_duel":np.column_stack([base_x,sham])}
    for k,x in stack.items(): predictions[k]=logistic_oof(x,target,fold)
    verified=pl.read_parquet(WORK/"production_group_pairs.parquet").filter(pl.col("both_winners_different_users"))
    verified_keys=verified["group_a"].to_numpy()*NODES+verified["group_b"].to_numpy()
    out={}
    for arm,mask in (("all",np.ones(len(a),bool)),("historical_both_won",np.isin(a*NODES+b,verified_keys))):
        loss={k:np.logaddexp(0.,z[mask])-target[mask]*z[mask] for k,z in predictions.items()}
        acc={k:(((z[mask]>0)==target[mask])*(z[mask]!=0.)+.5*(z[mask]==0.)).mean() for k,z in predictions.items()}
        comp={}
        for compare_to in ("r02_and_sizes","plus_shuffled_duel"):
            d=loss[compare_to]-loss["plus_true_duel"]
            comp[compare_to]=dict(mean=float(d.mean()),ci95=paired_bootstrap(d,user[mask])["ci95"])
        out[arm]={"fit_pairs":int(mask.sum()),"feeds":len(np.unique(feed[mask])),
                  "accuracy":acc,"oof_logloss":{k:float(loss[k].mean()) for k in stack},
                  "oof_logloss_reductions_vs":comp}
    out["scope"]="Randomized initial 7,533 feeds exclusively. First 5 different groups: one head has target and the whole opponent group has none. All preceding production data for fixed source model; deployment positions hidden, hence all source position terms zeroed. Pair-weighted, user-grouped OOF logistic includes r02 depth, fractional rank difference and group-size ratio with or without one source logit. This is conditional pair prediction; full ranking NDCG is not measured."
    (HERE/"duel_fit_transfer.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()
