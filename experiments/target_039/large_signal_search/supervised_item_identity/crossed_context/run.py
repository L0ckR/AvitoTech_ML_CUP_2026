"""Learn item-specific changes of context from observed opposite decisions on the same listings."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from .fields import WORK, WIDTH, features
from ..model import save_json, digest, index_of
from ...sequential_transducer.data import Shard, parts

HERE=Path(__file__).resolve().parent
SOURCE=WORK.parent
SETS={
    "train":("complete-early-crossed-menu-examples.npz","same_order"),
    "all":("crossed-menu-examples.npz","all"),
    "nearby":("crossed-menu-examples.npz","nearby"),
    "same_order":("crossed-menu-examples.npz","nearby_same_order")
}


def keys(feed,item):
    return (feed.astype("uint64")<<np.uint64(32))+item.astype("uint64")


def gather():
    WORK.mkdir(exist_ok=True,parents=True)
    menus={}; wanted=[]
    for name,(file,tag) in SETS.items():
        with np.load(SOURCE/file) as src:
            roster=src[tag+"_roster"]
            feed=roster[:,[2,2,3,3]]
            item=roster[:,[0,1,1,0]]
            buyer=roster[:,[4,4,5,5]]
            expected=keys(feed,item)
            menus[name]=(expected,src[tag+"_cos"],buyer)
            wanted.append(expected.ravel())
    requested=np.unique(np.concatenate(wanted))
    feed_ids=np.unique(requested>>np.uint64(32)).astype("i4")
    fields=np.empty((len(requested),WIDTH),"f4")
    position=np.empty(len(requested),"i2")
    length=np.empty(len(requested),"i2")
    label=np.full(len(requested),-1,"i1")
    uid=np.empty(len(requested),"i4")
    for k in parts("train"):
        s=Shard("train",k)
        feeds=np.flatnonzero(np.isin(s.feed,feed_ids))
        if not len(feeds): continue
        ix=np.repeat(feeds,s.size[feeds])
        row=np.repeat(s.offset[feeds]-np.r_[0,np.cumsum(s.size[feeds],dtype="i8")[:-1]],s.size[feeds])+np.arange(len(ix))
        loc,ok=index_of(requested,keys(s.feed[ix],s.iid[row]))
        j=loc[ok]; r=row[ok]; f=ix[ok]; n=s.size[f]
        assert np.all(label[j]<0) and len(np.unique(j))==len(j)
        fields[j]=features(s.x[r],s.rank2[r].astype("f4")/(2*n[:,None]),n)
        position[j],length[j],label[j],uid[j]=s.pos[r],n,s.target[r],s.uid[f]
    assert (label>=0).all()
    for name,(expected,cos,buyer) in menus.items():
        ix=np.searchsorted(requested,expected)
        assert np.array_equal(uid[ix],buyer) and np.all(label[ix]==[1,0,1,0])
        p=position[ix].astype("f8"); size=length[ix]
        # Relative position is used only in true ordinary displays.
        nu=np.stack((np.log1p(p), 1/np.log2(p+2), p/size,
                     (p<3).astype("f8"),(p<10).astype("f8"),(p<30).astype("f8")),axis=-1)
        nu=np.concatenate((nu[:,::2]-nu[:,1::2],cos[:,:,None]),axis=-1)
        diff=fields[ix[:,::2]]-fields[ix[:,1::2]]
        np.savez(WORK/(name+".npz"),diff=diff,nu=nu)
    print("context rows",len(requested),"train assignments",len(menus["train"][0]),flush=True)


def fit(design,offset,strength):
    design=np.asarray(design,dtype="f8")
    scale=np.sqrt(np.square(design).mean(0)).clip(1e-5)
    x=design/scale
    def objective(beta):
        logits=offset+x@beta
        loss=np.logaddexp(0.,-logits).mean()+.5*strength*np.dot(beta,beta)
        return loss, -(x.T@expit(-logits))/len(x)+strength*beta
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                 options=dict(gtol=2e-8,ftol=1e-13,maxiter=240))
    assert res.success and np.isfinite(res.fun),res.message
    return res.x/scale


def accuracy(margin):
    return dict(correct=int((margin>0).sum()),wrong=int((margin<0).sum()),ties=int((margin==0).sum()),
                accuracy=float(np.mean((margin>0)+.5*(margin==0))))


def train():
    with np.load(WORK/"train.npz") as z:
        dx,nu=z["diff"].astype("f8"),z["nu"]
    assign=dx.sum(1); ctx=nu.sum(1)
    b0=fit(ctx,0.,.025)
    offset=ctx@b0
    beta=fit(assign,offset,.1)
    flips=np.ones(len(assign))
    flips[np.random.default_rng(65773).permutation(len(flips))[:len(flips)//2]]=-1
    sham=fit(assign*flips[:,None],offset,.1)
    independent=dx.reshape(-1,WIDTH)
    native_context=nu.reshape(-1,nu.shape[-1])
    alt0=fit(native_context,0.,.025)
    alt=fit(independent,native_context@alt0,.1)
    np.savez(WORK/"weights.npz",personal=beta,sham=sham,ordinary=alt)
    report={}
    for name in SETS:
        with np.load(WORK/(name+".npz")) as z:
            x=z["diff"].astype("f8").sum(1); raw=z["nu"].sum(1)
        cos=raw[:,-1]; o=raw@b0; true=x@beta; fake=x@sham
        scores=dict(cosine=cos,nuisance=o,context_only=true,sham_only=fake,
                    ordinary_only=x@alt,cos_plus_context=b0[-1]*cos+true,
                    cos_plus_sham=b0[-1]*cos+fake,nuisance_plus_context=o+true,
                    nuisance_plus_sham=o+fake,cos_plus_ordinary=alt0[-1]*cos+x@alt)
        report[name]={k:accuracy(v) for k,v in scores.items()}
        report[name]["paired_real_vs_nuisance"]=dict(
            corrected=int(((o<=0)&(o+true>0)).sum()),spoiled=int(((o>0)&(o+true<=0)).sum()))
    save_json(HERE/"source.json",dict(samples=len(assign),nuisance=b0.tolist(),
              ordinary_nuisance=alt0.tolist(),personal=beta.tolist(),sham=sham.tolist(),
              ordinary=alt.tolist(),weight_sha256=digest(WORK/"weights.npz"),scores=report))
    print({k:(v["cosine"]["accuracy"],v["cos_plus_context"]["accuracy"],
              v["cos_plus_sham"]["accuracy"]) for k,v in report.items()},flush=True)


def export(split, outdir=WORK):
    ids,ref,num=(np.load(WORK/(n+".npy"),mmap_mode="r") for n in ("ref-ids","ref-mean","ref-n"))
    with np.load(outdir/"weights.npz") as src:
        arms=("personal","sham","ordinary")
        coefs=np.stack([src[k] for k in arms],axis=1)
    out=[]
    for k in parts(split):
        s=Shard(split,k)
        n=np.repeat(s.size,s.size)
        field=features(s.x,s.rank2.astype("f4")/(2*n[:,None]),n)
        match,ok=index_of(ids,s.iid)
        assert ok.all()
        count=num[match]
        res=((field-ref[match])@coefs) * (count/(count+5.))[:,None]
        assert np.isfinite(res).all() and (res[count==0]==0.).all()
        out.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,n=count,
                      **{name:res[:,j].astype("f4") for j,name in enumerate(arms)})))
    data=pl.concat(out).sort("feed_id","item_id")
    assert len(data)==data.select(pl.struct("feed_id","item_id").n_unique()).item()
    path=outdir/f"values-{split}.parquet"
    data.write_parquet(path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    print(split,"values",len(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("gather","train","export"))
    p.add_argument("--split",choices=("val","test"),default="val");args=p.parse_args()
    if args.action=="gather": gather()
    elif args.action=="train": train()
    else: export(args.split)
