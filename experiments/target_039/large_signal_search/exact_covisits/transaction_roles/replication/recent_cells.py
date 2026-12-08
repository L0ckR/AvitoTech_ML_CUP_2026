"""Construct three disjoint contemporary banks, including listings absent from the old graph."""
import ctypes
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from .stage import WORK,HERE,SEED,partition,FRESH,ROOT,parts,a


def setup():
    source=pl.read_parquet(FRESH/"donors.parquet").sort("doc")
    wanted=source["feed_id"].to_numpy()
    uid=source["user_id"].to_numpy()
    allowed=a(WORK,"future")>=0
    bucket=(((uid.astype("u8")*np.uint64(11400714819323198485))>>np.uint64(32))%3).astype("i4")
    bucket[~allowed]=-1
    assert (np.diff(wanted)>0).all()
    vector=np.empty((len(uid),128),"i1")
    lengths=np.empty(len(uid),"i4")
    cats=np.empty(len(uid),"i4")
    found=np.zeros(len(uid),bool)
    for p in parts("train"):
        folder=ROOT/"train"/f"{p:03d}"
        f=a(folder,"feed")
        index=np.minimum(np.searchsorted(wanted,f),len(wanted)-1)
        keep=wanted[index]==f
        ids=index[keep]
        assert np.array_equal(uid[ids],a(folder,"uid")[keep]) and not found[ids].any()
        found[ids]=True
        vector[ids]=a(folder,"user")[keep]
        lengths[ids]=a(folder,"hlen")[keep]
        cats[ids]=a(folder,"hcat")[keep,0]
    assert found.all()
    rng=np.random.default_rng(SEED+137)
    sample=rng.choice(np.flatnonzero((bucket==0)&np.any(vector,axis=1)),49152,replace=False)
    code=partition(vector[sample],vector)
    depth=np.digitize(lengths,[24,64,127]).astype("i4")
    time=source["timestamp"].to_numpy().astype("i8")//86400
    strata=time*256+depth*64+cats
    sham=code.copy()
    for k in range(3):
        valid=np.flatnonzero(bucket==k)
        i1=np.lexsort((rng.random(len(valid)),strata[valid]))
        i2=np.lexsort((rng.random(len(valid)),strata[valid]))
        sham[valid[i1]]=code[valid[i2]]
    for name,values in (("fold",bucket),("cell",code),("sham",sham),("depth",depth)):
        np.save(WORK/("recent-"+name+".npy"),values)
    return {"three_fresh_cohorts":[int((bucket==k).sum()) for k in range(3)],"all_excluded":int((bucket<0).sum()),"time_max":int(time.max())}


def export(split):
    base=FRESH/split
    g=[a(base,n) for n in ("hist_off","history","query_off","query_item","indptr","docs")]
    fold,cell,sham,depth=[a(WORK,"recent-"+k) for k in ("fold","cell","sham","depth")]
    kernel=HERE/"kernel.cpp"
    lib=WORK/("kernel-"+hashlib.sha256(kernel.read_bytes()).hexdigest()[:12]+".so")
    interface=ctypes.CDLL(str(lib))
    coverage=[]
    for k in range(3):
        active=(fold==k).astype("i4")
        x=np.zeros((len(g[3]),18),"f4")
        args=(*g,active,cell,sham,depth,x)
        interface.forecast(len(g[0])-1,len(active),len(g[4])-1,*[ctypes.c_void_p(v.ctypes.data) for v in args])
        assert np.isfinite(x).all() and (x>=0).all()
        np.save(WORK/f"features-recent-{split}-{k}.npy",x)
        coverage.append(int((x[:,6]>0).sum()))
    return coverage


if __name__=="__main__":
    report=setup()
    report["exact_confirmed_candidates_val"]=export("val")
    (HERE/"recent-stage.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
