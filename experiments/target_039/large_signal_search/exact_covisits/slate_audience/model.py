"""Estimate the extra value of relationships among listings for actual choice and full-slate NDCG."""
import argparse
import json

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from .data import EDGES, HERE, WORK, CHOICE
from ...supervised_item_identity.crossed_context.run import fit as fit_logistic
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,official_scorer

SIGNALS=("percent_cos","percent_f1","percent_f2","percent_f3","percent_f4","percent_f5")
ARMS=("real","shuffled","structural")


def metadata(split):
    if split in ("source","val"):
        q=pl.read_parquet(CHOICE/("production" if split=="source" else split)/"rows.parquet",
            columns=["feed_id","item_id","target","timestamp","category_id",*SIGNALS,*(["pos"] if split=="source" else [])])
    else:
        from ...sequential_transducer.data import Shard,parts,vectors
        pieces=[];bank=vectors(split)
        for p in parts(split):
            s=Shard(split,p)
            rank=s.rank2.astype("f4")/np.repeat(2*s.size.astype("f4"),s.size)[:,None]
            rank[s.rank2==0]=np.nan
            who=np.repeat(np.arange(len(s)),s.size)
            cos=np.empty(len(s.idx),"f4")
            for a in range(0,len(cos),16384):
                sl=slice(a,a+16384); idx=s.idx[sl]
                x=bank[np.maximum(idx,0)].astype("f4")
                u=s.user[who[sl]].astype("f4")
                den=np.maximum(1,np.linalg.norm(x,axis=1)*np.linalg.norm(u,axis=1))
                cos[sl]=(u*x).sum(1)/den
                cos[sl][idx<0]=np.nan
            pieces.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,category_id=s.cat,cos=cos,
                **{k:rank[:,j] for j,k in enumerate(SIGNALS[1:])})))
        q=pl.concat(pieces).sort("feed_id","item_id")
        q=q.with_columns(pl.col("cos").fill_nan(None)).with_columns((pl.col("cos").rank("average").over("feed_id")/pl.len().over("feed_id")).cast(pl.Float32).alias("percent_cos")).drop("cos")
    return q


def permute(keys):
    n=len(keys[0])
    ix=np.lexsort((np.random.default_rng(54821).random(n),*keys))
    groups=np.zeros(n-1,bool)
    for c in keys: groups |= c[ix[1:]]!=c[ix[:-1]]
    start=np.r_[0,np.flatnonzero(groups)+1]
    end=np.r_[start[1:],n]
    other=np.roll(ix,-1);other[end-1]=ix[start]
    perm=np.empty(n,"i4");perm[ix]=other
    for c in keys: assert np.array_equal(c,c[perm])
    return perm


def feature_block(split,bank,q,extra=None):
    f=q["feed_id"].to_numpy();cat=q["category_id"].to_numpy()
    n=len(f)
    meta=np.load(WORK/f"{split}-{bank}.npy",mmap_mode="r")
    e=np.memmap(WORK/f"{split}-{bank}.bin",mode="r",dtype=EDGES)
    assert len(meta)==n and np.array_equal(f[e["i"]],f[e["j"]])
    g=[]
    for name in ("w","p"):
        v=e[name]; mask=v>0
        half=csr_matrix((v[mask],(e["i"][mask],e["j"][mask])),shape=(n,n),dtype="f4")
        g.append((half+half.T).tocsr())
    deg,own=meta.T
    mass=[np.ravel(m.sum(1)) for m in g]
    struct=np.column_stack([np.log1p(mass[0]),mass[0]/(2.+deg),np.log1p(mass[1]),mass[1]/(2.+own),
                            np.log1p(g[0].getnnz(1)),np.log1p(g[1].getnnz(1))]).astype("f4")
    # Shuffle node identity within the same feed, category, direct match and degree/edge support.
    perm=permute([np.minimum((np.log2(deg+1)/2).astype("i4"),3),own>0,mass[0]>0,mass[1]>0,cat,f])
    inv=np.empty(n,"i4");inv[perm]=np.arange(n,dtype="i4")
    vals=q.select(SIGNALS).to_numpy().astype("f4"); vals=np.nan_to_num(vals,nan=.5)-.5
    query=np.column_stack([vals,own>0, np.log1p(own)/(1.+np.log1p(deg))]).astype("f4")
    if extra is not None:
        st,sz=components(f);top=np.repeat(np.maximum.reduceat(extra,st),sz)
        query=np.column_stack((query,np.exp(np.maximum(extra-top,-20)),np.tanh((extra-top+1)/2))).astype("f4")
    def project(permuted):
        z=query[inv] if permuted else query
        cols=[]
        for j,m in enumerate(g):
            a=(m@z)/(mass[j]+1)[:,None]
            if permuted: a=a[perm]
            cols.append(a)
        return np.column_stack(cols)
    mean=project(False);fake=project(True)
    assert np.all(mean[mass[0]==0]==0) and np.all(fake[mass[0]==0]==0)
    return struct,mean,fake


def source_pairs(q,direct):
    f=q["feed_id"].to_numpy(); y=q["target"].to_numpy(); t=q["timestamp"].to_numpy()
    pos=q["pos"].to_numpy(); cat=q["category_id"].to_numpy(); iid=q["item_id"].to_numpy()
    st,sz=components(f)
    uid=pl.read_parquet(CHOICE/"production/roster.parquet").sort("feed_id")
    assert np.array_equal(f[st],uid["feed_id"]) and uid["user_id"].n_unique()==len(uid)
    from ...sequential_transducer.data import Shard,parts
    excluded=np.unique(np.concatenate([Shard(s,k).uid for s in ("val","test") for k in parts(s)]))
    keep=~np.isin(uid["user_id"].to_numpy(),excluded)
    p=[];m=[]
    for a,n,ok in zip(st,sz,keep):
        if not ok:continue
        s=np.arange(a,a+n); hits=s[y[s]>0]
        if not len(hits):continue
        neg=s[(y[s]==0)&(pos[s]<n-2)]
        for h in hits[pos[hits]<n-2]:
            options=neg[(cat[neg]==cat[h])&(iid[neg]!=iid[h])&(np.abs(pos[neg]-pos[h])<=10)]
            if len(options):
                j=np.lexsort((iid[options],np.abs(pos[options]-pos[h]),direct[options]!=direct[h]))[0]
                p.append(h);m.append(options[j])
    p=np.array(p);m=np.array(m)
    cut=np.quantile(t[st][keep],2/3,method="lower")
    train=t[p]<cut
    return p,m,train,int(cut)


def source():
    q=metadata("source")
    s,r,c=feature_block("source","old",q)
    meta=np.load(WORK/"source-old.npy",mmap_mode="r")
    p,m,fit,cut=source_pairs(q,meta[:,1]>0)
    def diff(x):return (x[p]-x[m]).astype("f8")
    pos=q["pos"].to_numpy().astype("f4")
    static=np.nan_to_num(q.select(SIGNALS).to_numpy(),nan=.5)
    nuisance=diff(np.column_stack((static,np.log1p(meta),np.log1p(pos),1/np.log2(pos+2))))
    w0=fit_logistic(nuisance[fit],0.,.03);off=nuisance@w0
    out={};weights={};pred={"anchor":off}
    ds=diff(s)
    for name,msg in (("structural",None),("real",r),("shuffled",c)):
        x=ds if msg is None else np.column_stack((ds,diff(msg)))
        w=fit_logistic(x[fit],off[fit],.1);weights[name]=w;pred[name]=off+x@w
    connected=(s[p,0]>0)|(s[m,0]>0)
    for k,use in (("all",~fit),("linked",(~fit)&connected),("chosen_first",~fit&(pos[p]<pos[m])),
                  ("chosen_later",~fit&(pos[p]>pos[m]))):
        out[k]={name:dict(accuracy=float(np.mean((v[use]>0)+.5*(v[use]==0))),
                      logloss=float(np.logaddexp(0,-v[use]).mean())) for name,v in pred.items()}
        out[k]["pairs"]=int(use.sum())
    np.savez(WORK/"source-model.npz",**weights)
    (HERE/"source-results.json").write_text(json.dumps(dict(fit_pairs=int(fit.sum()),cut=cut,held=out),indent=2)+"\n")
    print(out,flush=True)


def designs(split,q,b):
    arms={k:[] for k in ARMS};source={k:[] for k in ARMS}
    with np.load(WORK/"source-model.npz") as z: ws={k:z[k] for k in ARMS}
    for bank in ("old","recent"):
        s,r,c=feature_block(split,bank,q,b)
        for k,v in (("real",r),("shuffled",c),("structural",None)):
            if v is None:
                arms[k].append(s);xd=s
            else:
                arms[k].extend((s,v))
                row=v.reshape(len(v),2,-1)[:,:,:-2].reshape(len(v),-1)
                xd=np.column_stack((s,row))
            source[k].append((xd@ws[k]).astype("f4"))
    result={k:np.column_stack(v) for k,v in arms.items()}
    result.update({"source_"+k:np.column_stack(v) for k,v in source.items()})
    return result


def evaluate():
    q=metadata("val");d,b,old,_=make_baseline()
    f,i,y,t=(d[k] for k in ("f","i","y","t"))
    for k,x in (("feed_id",f),("item_id",i),("target",y)): assert np.array_equal(q[k],x)
    signals=designs("val",q,b)
    weights={};judge=official_scorer()
    periods={"cal":d["prior"],"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    ref={k:assess(b[m],f[m],i[m],y[m],judge) for k,m in periods.items()}
    out={};preds={}
    for k,x in signals.items():
        w=target_fit(x[old].astype("f8"),b[old].astype("f8"),y[old],f[old]);weights[k]=w.tolist()
        v=(b.astype("f8")+x@w).astype("f4");preds[k]={};out[k]={}
        for h,m in periods.items():
            cur=assess(v[m],f[m],i[m],y[m],judge);preds[k][h]=cur
            r=ref[h]; yy=y[m]>0
            s=compare(cur,r,y[m])
            s.update(top10_enter=int((yy&(cur["rank"]<=10)&(r["rank"]>10)).sum()),
                     top10_exit=int((yy&(r["rank"]<=10)&(cur["rank"]>10)).sum()),
                     ndcg=float(cur["ndcg"].mean()))
            out[k][h]=s
        print(k,{h:z["delta"] for h,z in out[k].items()},flush=True)
    supp=signals["structural"].max(1)>0
    bounds={}
    for h,m in periods.items():
        yy=y[m];b0=b[m];support=supp[m]
        # Fixed unsupported order, all supported positives raised and negatives lowered.
        opt=np.where(support,b0+np.where(yy>0,2*np.ptp(b0)+1,-2*np.ptp(b0)-1),b0)
        mx=assess(opt,f[m],i[m],yy,judge)
        bounds[h]=dict(supported=int(support.sum()),covered_positives=int((support&(yy>0)).sum()),
            covered_from31=int((support&(yy>0)&(ref[h]["rank"]>30)).sum()),
            oracle=float((mx["ndcg"]-ref[h]["ndcg"]).mean()))
    contrasts={k:{h:compare(preds["real"][h],preds[k][h],y[m]) for h,m in periods.items()} for k in ("shuffled","structural")}
    rec=dict(weights=weights,results=out,bounds=bounds,real_versus=contrasts,official_rows=len(q),
             validation_holdouts_reused=True,baselines={k:float(v["ndcg"].mean()) for k,v in ref.items()})
    (HERE/"target-results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("source","evaluate"));a=p.parse_args()
    if a.action=="source":source()
    else:evaluate()
