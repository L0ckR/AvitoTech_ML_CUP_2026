"""Do past shoppers who chose opposite members of one group pair resemble today's shopper?"""
import json
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.group_error_budget.duel_fit_transfer import randomized_pairs,logistic_oof
from experiments.target_039.group_error_budget.duel_overlap import HERE,WORK
from experiments.target_039.group_error_budget.group_duel_support import NODES,TRAIN,VAL

SEED=395011
D=128


def vectors(path,feed_ids):
    v=(pl.scan_parquet(str(path/"impressions/*.parquet")).filter(pl.col("feed_id").is_in(
        pl.Series(np.unique(feed_ids).astype(np.int32)).implode())).select("feed_id","user_embedding").sort("feed_id").collect())
    arr=np.asarray(v["user_embedding"].to_list(),dtype=np.float32)
    index=np.searchsorted(v["feed_id"].to_numpy(),feed_ids)
    if not np.array_equal(v["feed_id"].to_numpy()[index],feed_ids) or arr.shape[1]!=D: raise ValueError("Missing user vector")
    return arr[index]


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-9)


def main():
    t=(pl.read_parquet(WORK/"production_duels.parquet").with_columns(
        pl.min_horizontal("node","other_node").alias("a"),pl.max_horizontal("node","other_node").alias("b"))
        .sort("timestamp","feed_id").unique(["user_id","a","b"],keep="first").sort("user_id","a","b"))
    a,b,yp,node,fp=(t[k].to_numpy() for k in ["a","b","target","node","feed_id"])
    first_a=a==node
    y=np.where(first_a,yp,1-yp).astype(bool)
    code=a*NODES+b
    pair_codes,g=np.unique(code,return_inverse=True)
    x=vectors(TRAIN,fp)
    valid=np.any(x!=0,axis=1)
    users=t["user_id"].to_numpy()
    # Estimate scale from one valid source vector per shopper, then apply the same transform to randomized.
    _,idx=np.unique(users[valid],return_index=True)
    bank=normalize(x[valid][idx])
    center,scale=bank.mean(0),bank.std(0).clip(.001)
    xs=normalize((normalize(x)-center)/scale)
    feed,sz,fold,user,aa,bb,ra,rb,na,nb,yy=randomized_pairs()
    xt=vectors(VAL,feed)
    eval_valid=xt.any(axis=1)
    xt=normalize((normalize(xt)-center)/scale)
    key=aa*NODES+bb
    pos=np.searchsorted(pair_codes,key).clip(max=len(pair_codes)-1)
    seen=pair_codes[pos]==key
    grp=g*2+first_a.astype(int)
    perm=np.arange(len(g))
    chosen=np.flatnonzero(valid)
    rng=np.random.default_rng(SEED)
    chosen=rng.permutation(chosen)
    ordered=chosen[np.argsort(grp[chosen],kind="stable")]
    starts=np.r_[0,1+np.flatnonzero(np.diff(grp[ordered]))]
    last=np.r_[starts[1:]-1,len(ordered)-1]
    cycle=np.roll(ordered,-1)
    cycle[last]=ordered[starts]
    perm[ordered]=cycle
    def build(rows):
        count=np.bincount(grp[valid]*2+y[valid],minlength=len(pair_codes)*4).reshape(-1,2)
        means=np.zeros((len(count)*2,D))
        np.add.at(means,grp[valid]*2+y[valid],xs[rows[valid]])
        means=means.reshape(-1,2,D)/np.maximum(count,1)[:,:,None]
        # Require *opposite outcomes at the same display orientation*. Weight noisy means by harmonic sample size.
        s=2*count[:,0]*count[:,1]/count.sum(1).clip(min=1)
        contrast=(means[:,1]-means[:,0])*s[:,None]
        mass=s.reshape(-1,2).sum(1)
        direction=contrast.reshape(-1,2,D).sum(1)/(8.+mass[:,None])
        return np.einsum("ij,ij->i",direction[pos],xt),mass
    true,mass=build(np.arange(len(grp)))
    null,control_mass=build(perm)
    np.testing.assert_array_equal(mass,control_mass)
    avail=seen & (mass[pos]>0) & eval_valid
    if not avail.any(): raise ValueError("No supported pairs")
    true[~avail]=0.
    null[~avail]=0.
    z0=np.column_stack([np.log(rb)-np.log(ra),(rb-ra)/sz,np.log(na)-np.log(nb)])
    estimates={name:logistic_oof(z,yy,fold) for name,z in [("r02_and_sizes",z0),
               ("plus_own",np.column_stack([z0,true])),("plus_swapped",np.column_stack([z0,null]))]}
    out={"production_distinct_shopper_pair_observations":len(t),"production_group_pairs_with_matched_opposites":int((mass>0).sum()),
         "all_fit_pairs":len(feed),"covered_fit_pairs":int(avail.sum()),"covered_fit_feeds":len(np.unique(feed[avail])),
         "covered_fit_users":len(np.unique(user[avail]))}
    for name,mask in (("covered",avail),("all",np.ones(len(feed),bool))):
        def acc(z):
            return ((z[mask]>0)==yy[mask])*(z[mask]!=0)+.5*(z[mask]==0)
        hits,hits0=acc(true),acc(null)
        d=hits-hits0
        report={"own_accuracy":float(hits.mean()),"swapped_accuracy":float(hits0.mean()),"r02_accuracy":float(acc(rb-ra).mean()),
                "own_minus_swapped":float(d.mean()),"paired_user_ci95":paired_bootstrap(d,user[mask])["ci95"],
                "own_ties":int((true[mask]==0.).sum())}
        losses={k:np.logaddexp(0,z[mask])-yy[mask]*z[mask] for k,z in estimates.items()}
        report["oof_logloss"]={k:float(v.mean()) for k,v in losses.items()}
        report["oof_own_minus_controls_logloss_reduction"]={}
        for k in ("r02_and_sizes","plus_swapped"):
            dv=losses[k]-losses["plus_own"]
            report["oof_own_minus_controls_logloss_reduction"][k]=dict(mean=float(dv.mean()),ci95=paired_bootstrap(dv,user[mask])["ci95"])
        out[name]=report
    out["procedure"]="One early production observation per shopper and unordered group pair. Only within identical pair and original display orientation with both outcomes from distinct known shoppers, subtract mean shopper vector of B-winners from A-winners. Pool the two orientations by harmonic observation count, with shrinkage of 8. Vectors normalized and diagonally whitened using only production users. Null reassigns whole vectors in a seeded random cycle within each precise pairing and display orientation. Apply both contrasts to normalized current shopper on first five distinct randomized fit group heads; zero for unsupported pairs, ties count half. No production position or held randomized outcomes for inference. OOF calibrations as in duel_fit_transfer.py. Exploratory probe, no model selection."
    (HERE/"shopper_ownership.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__": main()
