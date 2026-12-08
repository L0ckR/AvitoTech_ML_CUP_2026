"""Separate item-vector directions associated with stable f2 groups from product comparisons."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize

from .build import HERE,WORK
from .rank import enrich_group,lookup
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings,unit
from ..choice_expert.evaluate import prepare
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END,TUNE_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer


def basis():
    data=np.load(WORK/"cold_train.npz")
    train=np.flatnonzero(~data["held"])
    rng=np.random.default_rng(13952)
    train=rng.choice(train,320000,replace=False)
    g=data["label"][train]
    c=data["cat"][train]
    vec=unit(embeddings(RAW_TRAIN)[data["ix"][train]].astype(np.float32))
    mu=np.zeros((128,128),np.float32)
    np.add.at(mu,c,vec)
    mu=(mu/np.bincount(c,minlength=128).clip(1)[:,None]).astype(np.float32)
    v=vec-mu[c]
    means=np.zeros((g.max()+1,128),np.float32)
    np.add.at(means,g,v)
    n=np.bincount(g,minlength=len(means))
    means/=np.maximum(n,1)[:,None]
    between=means.T@(means*n[:,None])
    ev,U=np.linalg.eigh(between)
    d=np.searchsorted(np.cumsum(ev[::-1])/ev.sum(),.90)+1
    learned=U[:,-d:].astype(np.float32)
    random=np.linalg.qr(rng.normal(size=(128,d)))[0].astype(np.float32)
    np.savez(WORK/"basis.npz",U=learned,R=random)
    report={"groups_conditional_on_category":len(means)-1,"basis_fit_ids":len(train),"dimensions":int(d),
            "share_total_within_category_variance_explained_by_group_means":float(np.trace(between)/(v*v).sum())}
    return learned,random,report


def affinity(q,u,h,cat,hcat):
    dot=q@u
    if not len(h): return np.column_stack((dot,np.zeros((len(dot),6))))
    s=q@h.T
    match=cat[:,None]==hcat
    w=np.exp2(-np.arange(len(h)) / 12.)
    return np.column_stack((dot,s.max(1),s[:,:5].max(1),s@w/w.sum(),np.where(match,s,-1).max(1),
                            np.partition(s,-min(3,len(h)),axis=1)[:,-min(3,len(h)):].mean(1),
                            (s*(match*w)).sum(1)/(match*w).sum(1).clip(.02)))


def group_features(q,h,cat,hcat):
    if not len(h): return np.zeros((len(q),5))
    hit=(q[:,None]==h)&(q[:,None]>0)
    w=np.exp2(-np.arange(len(h))/12.)
    same=cat[:,None]==hcat
    n=hit.sum(1)
    return np.column_stack((np.log1p(n),(hit@w)/w.sum(),(hit[:,:4]).any(1),
                            (hit*(same*w)).sum(1)/(same*w).sum(1).clip(.02),n==0))


def build():
    U,R,report=basis()
    with np.load(WORK/"refined.npz") as d:
        ids,groups,conf=(d[k] for k in ("ids","group","confidence"))
    with np.load(WORK/"cold_val.npz") as d:
        predicted=d["label"][:,0].copy()
        confidence=d["prob"][:,0].copy()
    fields=["item_id","item_id__embedding_idx","category_id","f2"]
    hf=["history__item_id","history__item_id__embedding_idx","history__category_id"]
    val=pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=["feed_id","user_embedding",*fields,*hf]).sort("feed_id")
    output={n:[] for n in ["base","known","cold","real","random"]}
    flag=[]
    raw=embeddings(RAW_VAL)
    pairs=np.zeros(4,np.int64)
    def vectors(ix):
        z=raw[ix.clip(0)].astype(np.float32)
        z[ix<0]=0
        return unit(z)
    def fill(z,ix):
        use=(z==0)&(ix>=0)&(confidence[ix.clip(0)]>=.8)
        return np.where(use,predicted[ix.clip(0)],z)
    for row in val.iter_rows(named=True):
        item=np.asarray(row["item_id"]); order=np.argsort(item)
        item=item[order]; cat=np.asarray(row["category_id"],dtype=int)[order]
        f2=np.asarray(row["f2"],dtype=np.float32)[order]; ix=np.asarray(row["item_id__embedding_idx"])[order]
        hids=np.asarray(row[hf[0]],dtype=int)
        _,pos=np.unique(hids,return_index=True)
        pos=np.sort(pos[hids[pos]>0])[:96]
        hi=np.asarray(row[hf[1]],dtype=int)[pos]; hc=np.asarray(row[hf[2]],dtype=int)[pos]
        q,h=vectors(ix),vectors(hi)
        u=unit(np.asarray(row["user_embedding"],dtype=np.float32)[None,:])[0]
        allv=np.vstack((q,u[None,:],h))
        own,_=lookup(item,ids,groups,conf)
        past,_=lookup(hids[pos],ids,groups,conf)
        dictionary,status,multiplicity=enrich_group(f2,own,np.ones(len(own)))
        dense=fill(dictionary,ix)
        dense_past=fill(past,hi)
        output["known"].append(group_features(dictionary,past,cat,hc))
        output["cold"].append(group_features(dense,dense_past,cat,hc))
        output["base"].append(np.column_stack((affinity(q,u,h,cat,hc),f2,f2==0,np.log1p(multiplicity),status>0)))
        for name,b in (("real",U),("random",R)):
            geo=allv@b
            sem=unit(allv-geo@b.T); geo=unit(geo)
            sub=[]
            for s in (sem,geo):
                sub.append(affinity(s[:len(q)],s[len(q)],s[len(q)+1:],cat,hc))
            output[name].append(np.column_stack(sub))
        flag.append(np.column_stack((own==0,dictionary==0,dense>0)))
        # Evaluate fully cold item pairs against independent exact measured equality within the same slate.
        use=(own==0)&(ix>=0)&(confidence[ix.clip(0)]>=.8)&(f2>.015625)&(f2<.984375)
        if use.sum()>1:
            z=predicted[ix[use]]; t=f2[use].view(np.uint32)
            def num(x):
                counts=np.unique(x,return_counts=True)[1]
                return np.sum(counts*(counts-1)//2)
            a=num(z); yes=num(t); both=num((z.astype(np.uint64)<<32)|t)
            pairs+=[a,yes,both,int(use.sum()*(use.sum()-1)//2)]
    save={k:np.vstack(v).astype(np.float32) for k,v in output.items()}
    np.savez(WORK/"separate_validation.npz",**save,status=np.vstack(flag))
    a,y,b,n=map(int,pairs)
    report["cold_direct_pairs_all_val"]={"pairs":n,"same_prediction":a,"actually_same":y,
                                        "precision":b/max(a,1),"recall":b/max(y,1),"pair_base_rate":y/max(n,1)}
    (HERE/"spaces_basis.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


def fit(anchor,X,feed,target,fit):
    f=feed[fit]; y=target[fit].astype(float); start=np.r_[0,np.flatnonzero(np.diff(f))+1]
    ns=np.diff(np.r_[start,len(f)]); y/=np.repeat(np.add.reduceat(y,start),ns)
    mean=X[fit].mean(0,dtype=float); sd=X[fit].std(0,dtype=float).clip(.06)
    x=np.column_stack((anchor[fit],(X[fit]-mean)/sd))
    def loss(w):
        z=x@w; exp=np.exp(z-np.repeat(np.maximum.reduceat(z,start),ns))
        p=exp/np.repeat(np.add.reduceat(exp,start),ns)
        return (-y@np.log(p.clip(1e-99))/len(start)+.015*(w[1:]@w[1:]),
                x.T@(p-y)/len(start)+np.r_[0.,.030*w[1:]])
    opt=minimize(loss,np.r_[1.,np.zeros(X.shape[1])],method="L-BFGS-B",jac=True,
                 bounds=[(.05,8.)]+[(None,None)]*X.shape[1],options={"maxiter":200})
    assert opt.success,opt.message
    return opt.x[0]*anchor+((X-mean)/sd)@opt.x[1:]


def score():
    raw,fit_mask,ranks,anchor=prepare()
    feed,item,y,t=(raw[k].to_numpy() for k in ("feed_id","item_id","target","timestamp"))
    with np.load(WORK/"separate_validation.npz") as files:
        mats={key:files[key] for key in ("base","known","cold","real","random")}
    confs={"raw":("base",),"dictionary":("base","known"),"decoded":("base","known","cold"),
           "separated":("base","known","cold","real"),"random":("base","known","cold","random")}
    scores={"incumbent":ranks}
    for name,keys in confs.items():
        x=np.column_stack([mats[key] for key in keys])
        scores[name]=ordinal(feed,item,fit(anchor,x,feed,y,fit_mask))
    official=official_scorer()
    out={}
    for w,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        nd={k:per_feed_ndcg(feed[mask],y[mask],v[mask])[1] for k,v in scores.items()}
        off=official(pl.DataFrame({"feed_id":feed[mask],"target":y[mask],"score":scores["separated"][mask]}))
        np.testing.assert_allclose(off["ndcg"],nd["separated"].mean(),rtol=0,atol=1e-12)
        out[w]={"feeds":len(nd["incumbent"]),"ndcg":{k:float(v.mean()) for k,v in nd.items()},
                "delta_current":{k:float((v-nd["incumbent"]).mean()) for k,v in nd.items()},
                "separated_minus_random":float((nd["separated"]-nd["random"]).mean()),
                "decoded_minus_known":float((nd["decoded"]-nd["dictionary"]).mean())}
    (HERE/"spaces_rank.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    build()
    score()
