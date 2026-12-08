"""Fit paired listwise calibrators using prior-only Swing motif statistics."""
import argparse
import ctypes
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import polars as pl
from scipy.optimize import minimize

from evaluate import ranking_metrics
from ..aligned_history.compare import bootstrap
from ..donors.index import DEFAULT_CACHE, REFERENCE
from ..validation import FIT_END, TUNE_END, ARCHIVE

HERE = Path(__file__).resolve().parent
FEATURES = ["common_sum","common_max","pairs_sum","pairs_max","anchors","swing_sum","swing_max","swing_per_pair"]


def kernel(work):
    src = HERE / "swing.cpp"
    so = work / f"swing-{hashlib.sha256(src.read_bytes()).hexdigest()[:16]}.so"
    if not so.exists():
        with tempfile.NamedTemporaryFile(suffix=".so",dir=work,delete=False) as f:
            tmp=Path(f.name)
        try:
            subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",str(src),"-o",str(tmp)],check=True)
            tmp.replace(so)
        finally:
            tmp.unlink(missing_ok=True)
    lib=ctypes.CDLL(str(so))
    u4,i4,f4,u8=[np.ctypeslib.ndpointer(t,flags="C_CONTIGUOUS") for t in ("u4","i4","f4","u8")]
    lib.reverse_index.argtypes=[u4,u4,ctypes.c_int,u4,u4]
    lib.reverse_index.restype=None
    lib.lookup_swing.argtypes=[u4,u4,ctypes.c_int,u4,u4,ctypes.c_int,i4,i4,i4,f4,u8]
    lib.lookup_swing.restype=None
    return lib


def reverse(lib, graph, work):
    receipt=json.loads((graph/"index.json").read_text())
    if receipt["files"] != REFERENCE["source"]:
        raise ValueError("Unexpected graph")
    ptr,posts=[np.memmap(graph/f"history-{n}.bin",mode="r",dtype="u4") for n in ("ptr","post")]
    bp,bi=work/"buyer-offsets.npy",work/"buyer-items.npy"
    stamp=work/"reverse.json"
    if not stamp.exists():
        tmp=[p.with_suffix(".partial") for p in (bp,bi)]
        offsets=np.lib.format.open_memmap(tmp[0],mode="w+",dtype="u4",shape=((1<<22)+1,))
        items=np.lib.format.open_memmap(tmp[1],mode="w+",dtype="u4",shape=(len(posts),))
        lib.reverse_index(ptr,posts,len(ptr)-2,offsets,items)
        if int(offsets[-1])!=len(posts):
            raise ValueError("Reverse index misses donor pairs")
        offsets.flush()
        items.flush()
        del offsets,items
        for src,dst in zip(tmp,(bp,bi),strict=True):
            src.replace(dst)
        stamp.write_text(json.dumps(dict(edges=len(posts),source=receipt["files"])))
    elif json.loads(stamp.read_text())["source"]!=receipt["files"]:
        raise ValueError("Reverse index source changed")
    return ptr,posts,len(ptr)-2,np.load(bp,mmap_mode="r"),np.load(bi,mmap_mode="r")


def feature_table(raw, work, graph, split):
    path=work/f"{split}-features.parquet"
    if path.exists():
        return pl.read_parquet(path)
    lib=kernel(work)
    ads=reverse(lib,graph,work)
    counts=np.zeros(2,"u8")
    frames=[]
    paths=sorted((raw/split/"impressions").glob("part-*.parquet"))
    if len(paths)!=64:
        raise ValueError("Expected all official val/test shards")
    # Each packed post encodes the first observed six-hour interval in its high bits.
    from experiments.target_039.large_signal_search.retrieved_history_ranker.population import build
    max_source_end=build.ORIGIN + (int(ads[1].max())//(1<<22)+1)*build.WIDTH
    for file in paths:
        raw_data=pl.read_parquet(file,columns=["feed_id","timestamp","item_id","history__item_id",
                                               *(["target"] if split=="val" else [])])
        if raw_data["timestamp"].min() < max_source_end:
            raise ValueError("The evaluation split overlaps the donor observation period")
        size=raw_data["item_id"].list.len().to_numpy()
        offsets=np.r_[np.int32(0),size.cumsum(dtype="i4")]
        anchors=raw_data["history__item_id"].list.head(64)
        n=anchors.list.len().fill_null(0).to_numpy()
        hist=np.zeros((len(raw_data),64),"i4")
        hist[np.arange(64)[None,:] < n[:,None]]=anchors.filter(pl.Series(n>0)).explode().to_numpy()
        flat=raw_data.drop("history__item_id","timestamp").explode("item_id",*(["target"] if split=="val" else []))
        iid=np.ascontiguousarray(flat["item_id"].to_numpy(),"i4")
        x=np.zeros((len(iid),len(FEATURES)),"f4")
        lib.lookup_swing(*ads,len(size),offsets,iid,hist,x,counts)
        frames.append(flat.with_columns([pl.Series(k,x[:,j]) for j,k in enumerate(FEATURES)]))
    frame=pl.concat(frames).sort("feed_id","item_id")
    if frame.height!={"val":1389971,"test":2904806}[split] or frame.select(pl.struct("feed_id","item_id").n_unique()).item()!=frame.height:
        raise ValueError("Evaluation keys are incomplete")
    temp=path.with_suffix(".partial")
    frame.write_parquet(temp)
    temp.replace(path)
    (work/f"{split}-counts.json").write_text(json.dumps(dict(anchor_pairs=int(counts[0]),sampled=int(counts[1]))))
    return frame


def offsets(feed):
    start=np.r_[0,np.flatnonzero(np.diff(feed))+1]
    return start,np.diff(np.r_[start,len(feed)])


def fit(x,y,feed,mask,*,nonnegative=False):
    train, yy = x[mask].astype("f8"),y[mask].astype(float)
    start,n=offsets(feed[mask])
    scale=train.std(0).clip(.1)
    train/=scale
    target=yy/np.repeat(np.add.reduceat(yy,start).clip(1),n)
    if (np.add.reduceat(yy,start)==0).any():
        raise ValueError("Unexpected zero-positive training feed")
    def objective(w):
        logit=train@w
        logit-=np.repeat(np.maximum.reduceat(logit,start),n)
        exp=np.exp(logit)
        sumexp=np.add.reduceat(exp,start)
        error=exp/np.repeat(sumexp,n)-target
        penalty=2e-4
        loss=(np.log(sumexp).sum()-logit@target)/len(n) + .5*penalty*(w@w)
        grad=train.T@error/len(n)+penalty*w
        return loss,grad
    w=np.zeros(train.shape[1])
    w[0]=1
    bounds=[(0.,None)]*len(w) if nonnegative else None
    res=minimize(objective,w,jac=True,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=200,ftol=1e-12,gtol=1e-7))
    if not res.success:
        raise ValueError(res.message)
    coef=res.x/scale
    return (x@coef).astype("f4"),coef.tolist()


def ndcg(f,y,s):
    start,n=offsets(f)
    order=np.lexsort((y,-s,f))
    discount=1/np.log2(np.arange(max(n))+2)
    dcg=np.add.reduceat(y[order]*discount[np.arange(len(y))-np.repeat(start,n)],start)
    ideal=np.r_[0,discount.cumsum()][np.add.reduceat(y,start,dtype=np.int64)]
    values=np.divide(dcg,ideal,out=np.ones_like(dcg),where=ideal>0)
    np.testing.assert_allclose(values.mean(),ranking_metrics(f,y,s)["ndcg"],atol=1e-13,rtol=0)
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--work",type=Path,default=Path(".cache/target040/swing"))
    p.add_argument("--graph",type=Path,default=DEFAULT_CACHE)
    p.add_argument("--scores",type=Path,default=Path(".cache/target040/warm_adaptation/candidate-validation.parquet"))
    p.add_argument("--column",default="pretrained")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    with (args.work/"compute.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        frame=feature_table(args.raw,args.work,args.graph,"val")
    keys=["feed_id","item_id"]
    base=pl.read_parquet(args.scores,columns=[*keys,args.column]).select(*keys,pl.col(args.column).alias("base"))
    meta=pl.read_parquet(sorted((args.raw/"val/impressions").glob("part-*.parquet")),columns=["feed_id","timestamp","user_id"])
    frame=frame.join(base,on=keys,how="left",validate="1:1").join(meta,on="feed_id",validate="m:1").sort(keys)
    if len(base)!=len(frame) or frame["base"].null_count() or not frame["base"].is_finite().all():
        raise ValueError("Candidate keys or scores differ")
    f,t,u,y=[frame[k].to_numpy() for k in ("feed_id","timestamp","user_id","target")]
    m=(t<=FIT_END) & ~np.isin(u,np.unique(u[(t>FIT_END)&(u>0)]))
    start,n=offsets(f)
    if int(m[start].sum())!=7533:
        raise ValueError("Invalid calibration roster")
    x=frame.select("base",*FEATURES).to_numpy()
    scores={"parent":x[:,0].astype("f4")}
    coeff={}
    for name,width in (("counts",6),("swing",9)):
        scores[name],coeff[name]=fit(x[:,:width],y,f,m)
    feed_values={key:ndcg(f,y,score) for key,score in scores.items()}
    ref=pl.DataFrame({"feed_id":f[start]}).join(pl.read_parquet(ARCHIVE,columns=["feed_id","issued_swa512"]),on="feed_id",how="left",validate="1:1",maintain_order="left")
    feed_values["issued_swa512"]=ref["issued_swa512"].to_numpy()
    result={}
    for name,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        wave=mask[start]
        if not np.isfinite(feed_values["issued_swa512"][wave]).all():
            raise ValueError("Incomplete SWA512 reference in held-out wave")
        values={k:float(v[wave].mean()) for k,v in feed_values.items()}
        d=(feed_values["swing"]-feed_values["counts"])[wave]
        supported=(x[:,3]>0)&mask
        result[name]=dict(ndcg=values,delta_counts_to_parent=values["counts"]-values["parent"],
                          delta_swing_to_counts=float(d.mean()),paired_ci95=bootstrap(d,u[start][wave],f[start][wave],629),
                          supported_rows=int(supported.sum()),supported_positives=int(y[supported].sum()),
                          feeds=int(wave.sum()))
    result=dict(waves=result,coefficients=coeff,features=FEATURES,counts=json.loads((args.work/"val-counts.json").read_text()),
                fit_feeds=7533,score_path=str(args.scores),score_column=args.column,
                score_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest(),
                implementation_sha256=hashlib.sha256((HERE/"swing.cpp").read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["waves"]),flush=True)


if __name__=="__main__":
    main()
