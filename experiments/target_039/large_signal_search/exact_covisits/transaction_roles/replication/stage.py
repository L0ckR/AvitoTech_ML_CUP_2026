"""Donor cells from earlier published buyer vectors, and genuinely independent future cohorts."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from ....sequential_transducer.data import ROOT, parts
from ...release.features import OUT
from ...recent.data import WORK as FRESH
from ...data import SHARED

WORK=Path("/tmp/avito-covisit-replication-market")
HERE=Path(__file__).resolve().parent
SEED=360125
DEPTH=9


def a(p,k):
    return np.load(p/(k+".npy"),mmap_mode="r")


def normalize(x):
    x=x.astype("f4")
    return x/np.maximum(.1,np.linalg.norm(x,axis=1,keepdims=True))


def partition(sample,all_vectors):
    # A median split along the leading principal direction at every occupied node.
    train=normalize(sample)
    group=np.zeros(len(train),"i4")
    nodes=[]
    for lev in range(DEPTH):
        axes=np.zeros((2**lev,128),"f4")
        cuts=np.zeros(2**lev,"f4")
        new=np.zeros_like(group)
        for node in range(2**lev):
            ix=np.flatnonzero(group==node)
            assert len(ix)>=50
            pts=train[ix]
            centered=pts-pts.mean(0)
            axes[node]=np.linalg.eigh(centered.T@centered)[1][:,-1]
            projection=pts@axes[node]
            cuts[node]=np.median(projection)
            new[ix]=2*node+(projection>cuts[node])
        nodes.append((axes,cuts))
        group=new
    code=np.empty(len(all_vectors),"i4")
    for j in range(0,len(code),8192):
        chunk=all_vectors[j:j+8192]
        x=normalize(chunk)
        g=np.zeros(len(x),"i4")
        for axes,cuts in nodes:
            g=2*g+(np.einsum("ij,ij->i",x,axes[g])>cuts[g])
        code[j:j+len(g)]=np.where(np.any(chunk,axis=1),g,512)
    return code


def main():
    WORK.mkdir(exist_ok=True)
    official=np.unique(np.concatenate([a(ROOT/s/f"{p:03d}","uid") for s in ("val","test") for p in parts(s)]))
    old=pl.read_parquet(SHARED/"donors.parquet").sort("doc")
    new=pl.read_parquet(FRESH/"donors.parquet").sort("doc")
    uid=old["user_id"].to_numpy()
    new_uid=new["user_id"].to_numpy()
    wanted=old["feed_id"].to_numpy()
    assert np.all(wanted[1:]>wanted[:-1]) and np.array_equal(old["doc"],np.arange(len(uid)))
    vectors=np.empty((len(uid),128),"i1")
    hlen=np.empty(len(uid),"u1")
    cat=np.empty(len(uid),"u1")
    found=np.zeros(len(uid),bool)
    for n in parts("train"):
        folder=ROOT/"train"/f"{n:03d}"
        feed=a(folder,"feed")
        ix=np.minimum(np.searchsorted(wanted,feed),len(uid)-1)
        present=wanted[ix]==feed
        dest=ix[present]
        assert np.array_equal(uid[dest],a(folder,"uid")[present]) and not found[dest].any()
        found[dest]=True
        vectors[dest]=a(folder,"user")[present]
        hlen[dest]=a(folder,"hlen")[present]
        cat[dest]=a(folder,"hcat")[present,0]
    assert found.all()
    keep=~np.isin(uid,official)
    rng=np.random.default_rng(SEED)
    subset=rng.choice(np.flatnonzero(keep & np.any(vectors,1)),49152,replace=False)
    code=partition(vectors[subset],vectors)
    depth=np.digitize(hlen,[24,64,127])
    valid=np.flatnonzero(keep)
    band=((old["timestamp"].to_numpy().astype("i8")-int(old["timestamp"].min()))//(2*86400))*300+depth*64+cat
    sort1=np.lexsort((rng.random(len(valid)),band[valid]))
    sort2=np.lexsort((rng.random(len(valid)),band[valid]))
    shuffled=code.copy()
    shuffled[valid[sort1]]=code[valid[sort2]]
    for k,x in (("old_active",keep),("cell",code),("sham",shuffled),("depth",depth)):
        np.save(WORK/(k+".npy"),x.astype("i4"))
    allowed=(~np.isin(new_uid,uid))&(~np.isin(new_uid,official))
    split=(new_uid.astype("u8")*np.uint64(11400714819323198485))>>np.uint64(63)
    labels=np.where(allowed,split.astype("i4"),-1)
    np.save(WORK/"future.npy",labels.astype("i4"))
    assert old["timestamp"].max()<new["timestamp"].min()
    assert new["timestamp"].max()<min(a(ROOT/"val"/f"{p:03d}","timestamp").min() for p in parts("val"))
    counts=dict(old=int(keep.sum()),future_train=int((labels==0).sum()),future_held=int((labels==1).sum()),
                official_known_users=int((official>0).sum()),overlap_between_periods_removed=int(np.isin(new_uid,uid).sum()),
                latest_visible=int(old["timestamp"].max()),first_future=int(new["timestamp"].min()),latest_future=int(new["timestamp"].max()),
                market_cells=int(np.unique(code[keep]).size),training_partitions=49152,
                changed_cluster_after_sham=float(np.mean(shuffled[keep]!=code[keep])))
    (HERE/"stage.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts,flush=True)


if __name__=="__main__":
    main()
