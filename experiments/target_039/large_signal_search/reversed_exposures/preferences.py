"""Share buyer-conditional slopes between reversed exposures, condition out fixed listing preference."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .choices import WORK,HERE,ROSTER
from ..market.graph import embeddings,RAW_TRAIN
from features import candidate_features
from ..choice_expert.evaluate import prepare,components,centered,calibration,ranked_metrics,transfer,BINS,FIT_END,TUNE_END
from ..choice_expert.release.second import HERE as RELEASE,WORK as CHOICE

FEATS=["f1","f2","f3","f4","f5","embedding_cosine","history_cosine_max","history_cosine_mean",
       "f1_feed_rank","f2_feed_rank","f3_feed_rank","f4_feed_rank","f5_feed_rank","embedding_cosine_feed_rank"]
TRAIN_PATH=Path("/tmp/avito-expand120-20261120/feature-inventory.json")
VAL_PATH="/tmp/avito-ml-cup-2026/prep-r01-output/features/val/*.parquet"


def matrix(frame):
    x=frame.select(FEATS).to_numpy().astype(np.float64)
    x=np.nan_to_num(x,nan=.5)
    x=np.column_stack([x,*[x[:,j]**2 for j in (0,1,2,3,4,5,6,7)],
                         x[:,5]*x[:,6],x[:,6]*x[:,0],x[:,5]*x[:,2]])
    assert np.isfinite(x).all()
    return x


def build_source(panel):
    roles=pl.concat([panel.select("split","pair_index","flip","feed_id",
             ((pl.col("key")//2**32) if role==0 else (pl.col("key")%2**32)).cast(pl.Int64).alias("item_id"),
             pl.lit(role).alias("role")) for role in (0,1)])
    keys=roles.select("feed_id","item_id").unique()
    parts=[]
    for f in json.loads(TRAIN_PATH.read_text()).values():
        d=(pl.scan_parquet(f).select("feed_id","item_id",*FEATS)
           .filter(pl.col("feed_id").is_in(keys["feed_id"].implode())).collect().join(keys,on=["feed_id","item_id"],how="semi"))
        parts.append(d)
    existing=pl.concat(parts).select("feed_id","item_id")
    missing=keys.join(existing,on=["feed_id","item_id"],how="anti")
    print("original features missing",len(missing),"of",len(keys),flush=True)
    if len(missing):
        fids=missing["feed_id"].unique()
        chunks=[]
        for f in json.loads(ROSTER.read_text()).values():
            raw=pl.scan_parquet(f).filter(pl.col("feed_id").is_in(fids.implode())).collect()
            if len(raw):chunks.append(raw)
        part=WORK/"feature-fallback.parquet"
        pl.concat(chunks).write_parquet(part)
        fresh=candidate_features(part,embeddings(RAW_TRAIN)).select("feed_id","item_id",*FEATS).join(missing,on=["feed_id","item_id"],how="semi")
        parts.append(fresh.cast(parts[0].schema))
    d=roles.join(pl.concat(parts),on=["feed_id","item_id"],validate="m:1").sort("split","pair_index","flip","role")
    assert len(d)==len(roles)
    d.write_parquet(WORK/"pair_features.parquet")
    return d


def fit(x,y):
    # x includes an intercept for selection of the earlier position in both slates.
    def obj(w):
        q=x@w
        reg=np.r_[0.,np.full(len(w)-1,.025)]
        return np.logaddexp(0.,q*(1-2*y)).mean()+.5*reg@(w*w),x.T@(expit(q)-y)/len(y)+reg*w
    res=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"ftol":1e-12})
    assert res.success
    return res.x


def evaluate_source(x,y,w):
    p=expit(x@w)
    return {"n":len(y),"earlier_won_twice":int(y.sum()),
            "logloss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),"accuracy":float(np.mean((p>=.5)==y))}


def main():
    panel=pl.read_parquet(WORK/"panel.parquet").sort("split","pair_index","flip")
    support=pl.read_parquet(WORK/"support.parquet")
    panel=panel.join(support,on=["key","split"],validate="m:1").sort("split","pair_index","flip")
    d=pl.read_parquet(WORK/"pair_features.parquet") if (WORK/"pair_features.parquet").exists() else build_source(panel)
    idx=panel.filter(pl.col("flip")==0)
    train=idx["split"].to_numpy()=="train";held=~train
    strong=idx["supported"].to_numpy()
    X=matrix(d).reshape(len(idx),2,2,-1)
    diff=X[:,:,0]-X[:,:,1]
    cross=diff[:,0]-diff[:,1]
    yy=panel["a_won"].to_numpy().reshape(-1,2)
    disc=yy[:,0]!=yy[:,1]
    y=yy[:,0].astype(float)
    order=np.log((3+panel["bottom_pos"].to_numpy())/(3+panel["top_pos"].to_numpy())).reshape(-1,2)
    # Position difference in log rank in each view, mean rank, and slate size.
    upper=np.log(3+panel["top_pos"].to_numpy()).reshape(-1,2)
    size=np.log(panel["size"].to_numpy()).reshape(-1,2)
    source_pos=np.column_stack([order.mean(1),np.min(order,axis=1),upper.mean(1),size.mean(1)])
    features=[]; models={}
    src={"all_panels":{},"conditional":{}}
    for name,gate in (("supported",strong),("all",np.ones(len(train),bool))):
        a=gate&train&disc
        b=gate&held&disc
        cx=cross[a].std(0).clip(.01)
        pos=(source_pos-source_pos[a].mean(0))/source_pos[a].std(0).clip(.01)
        nuisance=np.column_stack([np.ones(len(y)),pos])
        full=np.column_stack([nuisance,cross/cx])
        categories=idx["category_id"].to_numpy()[a]
        by_order=np.digitize(order[a].mean(1),[.3,1.])
        buckets=categories*4+by_order
        ctrl=y[a].copy();rng=np.random.default_rng(74)
        for z in np.unique(buckets):
            ids=np.flatnonzero(buckets==z);ctrl[ids]=ctrl[rng.permutation(ids)]
        posw=fit(nuisance[a],y[a]);real=fit(full[a],y[a]);perm=fit(full[a],ctrl)
        src["all_panels"][name]={period:{"pairs":int((gate&sel).sum()),"discordant":int((gate&sel&disc).sum()),
                   "users":panel.filter(pl.Series(np.repeat(gate&sel,2)))["user_id"].n_unique(),
                   "orientation_exposures":int(idx["n"].to_numpy()[gate&sel].sum())} for period,sel in (("train",train),("held",held))}
        src["conditional"][name]={period:{m:evaluate_source(xx[sel],y[sel],w) for m,xx,w in
              (("position_only",nuisance,posw),("real",full,real),("permuted",full,perm))}
              for period,sel in (("train",a),("held",b))}
        for nm,w in (("real",real),("permuted",perm)):
            models[f"{name}_{nm}"]=w[nuisance.shape[1]:]/cx
    print(json.dumps(src),flush=True)
    raw,fitmask,_,anchor=prepare()
    st,sz=components(raw["feed_id"].to_numpy())
    half=pl.read_parquet(CHOICE/"validation-predictions-equal-42-666.parquet")
    releases=json.loads((RELEASE/"equal-42-666.json").read_text())
    w=releases["weights"]["personal_vs_intrinsic"]
    x=half["direct"].to_numpy().astype(float)-half["intrinsic"].to_numpy().astype(float)
    improved=(w["base"]*anchor+w["expert"]*centered(x,st,sz)/w["scale"]).astype("f4")
    ff,ii,yy,tt=[raw[k].to_numpy() for k in ("feed_id","item_id","target","timestamp")]
    val=pl.read_parquet(VAL_PATH,columns=["feed_id","item_id","target",*FEATS]).sort("feed_id","item_id")
    for k in ("feed_id","item_id","target"): assert np.array_equal(val[k].to_numpy(),raw[k].to_numpy()) and np.array_equal(half[k].to_numpy(),raw[k].to_numpy())
    xx=matrix(val)
    scores={"release":improved};weights={};waves={}
    for name,coef in models.items():
        sig=xx@coef
        scores[name],weights[name]=calibration(improved.astype(float),sig,yy,ff,fitmask,st,sz)
    bins=json.loads(BINS.read_text())["bins"]
    for wave,sel in (("early",(tt>FIT_END)&(tt<=TUNE_END)),("late",tt>TUNE_END)):
        f,i,y=ff[sel],ii[sel],yy[sel]
        sizes=components(f)[1]
        metrics={k:ranked_metrics(v[sel],f,i,y)[0] for k,v in scores.items()}
        np.testing.assert_allclose(metrics["release"].mean(),releases["waves"][wave]["metrics"]["add_personal_vs_intrinsic"]["ndcg"],rtol=0,atol=1e-12)
        waves[wave]={k:{"ndcg":float(v.mean()),"delta_release":float((v-metrics["release"]).mean()),"delta_public_length_weights":transfer(v-metrics["release"],sizes,bins)} for k,v in metrics.items()}
        for name in ("all","supported"):
            waves[wave][name+"_real"]["delta_permuted"]=float((metrics[name+"_real"]-metrics[name+"_permuted"]).mean())
    out={"source":src,"calibration":weights,"waves":waves}
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(waves),flush=True)


if __name__=="__main__":main()
