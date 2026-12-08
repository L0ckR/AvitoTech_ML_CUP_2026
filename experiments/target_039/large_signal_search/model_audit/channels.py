"""Quantify separate profile channels and fit a counterfactual correction on older OOF feeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import OOF, SEEDS
from experiments.target_039.position_permutation.mid_refit.evaluate import reference

OUT=Path(__file__).resolve().parent
SCRATCH=Path("/tmp/avito-personalization-counterfactual")
KEYS=["feed_id","item_id","target"]


def geometry(s):
    f=s["feed_id"].to_numpy()
    st=np.r_[0,1+np.flatnonzero(np.diff(f))]
    sz=np.diff(np.r_[st,len(f)])
    def center(v):
        return v-np.repeat(np.add.reduceat(v,st)/sz,sz)
    def std(v):
        return (np.add.reduceat(v*v,st)/sz).clip(1e-8)**.5
    def cor(a,b):
        return (np.add.reduceat(a*b,st)/sz/std(a)/std(b)).clip(-1,1)
    def pairwise_average(c,d):
        return center((s[c].to_numpy().astype(float)+s[d].to_numpy())/2)
    own=center(s["own"].to_numpy().astype(float))
    donor=pairwise_average("buyer_a","buyer_b")
    user=pairwise_average("ownuser_ahistory","ownuser_bhistory")
    history=pairwise_average("auser_ownhistory","buser_ownhistory")
    u=user-donor
    h=history-donor
    joint=own-user-history+donor
    shift_cols=np.column_stack([u,h,joint])
    feedcols=np.column_stack([std(u),std(h),cor(u,h),std(joint),np.log(sz)])
    return st,sz,shift_cols, feedcols,dict(own=own,donor=donor,user=user,history=history)


def anchors(s,ranks):
    st,sz,*_=geometry(s)
    own=s["own"].to_numpy()
    ids=s["item_id"].to_numpy()
    anchor=np.empty(len(s),float)
    for l,n in zip(st,sz):
        ix=slice(l,l+n)
        order=np.lexsort((ids[ix],ranks[ix]))
        anchor[l+order]=np.sort(own[ix]).astype(float)+np.arange(n)*1e-9
    return anchor


def oof_scores():
    s=pl.read_parquet(sorted(SCRATCH.glob("fold-*.parquet"))).sort("feed_id","item_id")
    assert s["feed_id"].n_unique()>5900 and len(s)==len(s.unique(KEYS))
    ranks=[]
    for seed in SEEDS:
        o=pl.read_parquet(OOF/f"oof_nn_seed-{seed}.parquet").filter(pl.col("feed_id").is_in(s["feed_id"].unique().implode())).sort("feed_id","item_id")
        assert o.select(KEYS).cast(s.select(KEYS).schema).equals(s.select(KEYS))
        if seed==666:
            centered=s["own"].to_numpy()-o["score"].to_numpy()
            assert np.quantile(abs(centered),.99)<.01, np.quantile(abs(centered),[.5,.9,.99])
        ranks.append(ordinal(o["feed_id"].to_numpy(),o["item_id"].to_numpy(),o["score"].to_numpy()))
    return s,ordinal(s["feed_id"],s["item_id"],np.mean(ranks,axis=0))


def fit(st,sz,target,x):
    y=target/np.repeat(np.add.reduceat(target,st),sz)
    pen=np.full(x.shape[1],.012)
    pen[0]=0.
    def loss(w):
        logits=x@w
        shift=logits-np.repeat(np.maximum.reduceat(logits,st),sz)
        exp=np.exp(shift)
        p=exp/np.repeat(np.add.reduceat(exp,st),sz)
        return -y@np.log(p.clip(1e-100))/len(st)+.5*(pen*w)@w, x.T@(p-y)/len(st)+pen*w
    result=minimize(loss,np.r_[1.,np.zeros(len(pen)-1)],method="L-BFGS-B",jac=True,
                    bounds=[(.1,5.)]+[(-2,2)]*(len(pen)-1))
    assert result.success
    return result.x


def main(fit_oof):
    base,_,_,incumbent,_,_,_=reference()
    s=pl.read_parquet(SCRATCH/"scores.parquet")
    cross=pl.read_parquet(SCRATCH/"cross.parquet")
    assert s.select(KEYS).equals(cross.select(KEYS))
    assert base.select(KEYS).equals(s.select(KEYS).cast(base.select(KEYS).schema))
    s=s.with_columns(cross.select(pl.exclude(KEYS)).get_columns())
    f=s["feed_id"].to_numpy()
    i=s["item_id"].to_numpy()
    y=s["target"].to_numpy()
    mask=base["tuning"].to_numpy()
    def nd(score):
        rank=ordinal(f,i,score)
        return np.array([per_feed_ndcg(f[m],y[m],rank[m])[1].mean() for m in (mask,~mask)])
    st,sz,comp,global_features,score=geometry(s)
    raw={key:nd(v).tolist() for key,v in score.items()}
    # Direct differences average over identical donor mixtures across both contrasts.
    contrasts={k:(np.array(raw[a])-raw[b]).tolist() for k,a,b in
               [("own_minus_user_only","own","user"),("own_minus_history_only","own","history"),
                ("user_only_minus_donors","user","donor"),("history_only_minus_donors","history","donor")]}
    report=dict(raw_ndcg=raw,comparisons=contrasts,base=nd(incumbent).tolist())
    if fit_oof:
        old,oldrank=oof_scores()
        oldst,oldsz,oldcomp,oldglobals,_=geometry(old)
        oldy=old["target"].to_numpy()
        scales=oldcomp.std(0).clip(.05)
        cm=oldglobals.mean(0)
        cs=oldglobals.std(0).clip(.05)
        def design(a,c,g,n,conditional):
            normalized=c/scales
            cols=[a[:,None],normalized]
            if conditional:
                gate=np.repeat(np.clip((g-cm)/cs,-3,3),n,axis=0)
                cols.append((normalized[:,:,None]*gate[:,None,:]).reshape(len(a),-1))
            return np.column_stack(cols)
        olda=anchors(old,oldrank)
        helda=anchors(s,incumbent)
        np.testing.assert_allclose(nd(helda),nd(incumbent),atol=1e-13)
        report["oof_feeds"]=len(oldst)
        report["oof_rows"]=len(old)
        fits={}
        for conditional in (False,True):
            x=design(olda,oldcomp,oldglobals,oldsz,conditional)
            weights=fit(oldst,oldsz,oldy,x)
            pred=design(helda,comp,global_features,sz,conditional)@weights
            val=nd(pred)
            ranks=ordinal(f,i,pred)
            # Ordinal can be equal numerically cross-feature but above zero-score ties addressed.
            delta1=(ranks==np.repeat(sz,sz))&(incumbent!=np.repeat(sz,sz))
            fits["conditional" if conditional else "global"]={
                "weights":weights.tolist(),"ndcg":val.tolist(),"delta":(val-nd(incumbent)).tolist(),
                "changed_top1":[int(delta1[m].sum()) for m in (mask,~mask)]}
        report["oof_transfer"]=fits
    path=OUT/("channels.json" if fit_oof else "raw_channels.json")
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fit",action="store_true")
    main(p.parse_args().fit)
