"""Build prior-action states for the exact posting lists and score full official slates."""
import argparse
import ctypes
import hashlib
import json
import subprocess

import numpy as np
import polars as pl

from .stage import BANK, QUERY, WORK, HERE, CUT, DIM, onefile, raw_dir, project


def kernel():
    code=HERE/"kernels.cpp"
    so=WORK/("kernels-"+hashlib.sha256(code.read_bytes()).hexdigest()[:12]+".so")
    if not so.exists():
        subprocess.run(["g++","-O3","-march=native","-fopenmp","-shared","-std=c++17","-fPIC",str(code),"-o",str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    ptr=np.ctypeslib.ndpointer
    def sig(items):
        return [ctypes.c_int if x=="int" else ptr(dtype=x,flags="C_CONTIGUOUS") for x in items.split()]
    lib.snapshots.argtypes=sig("int u1 i4 i4 i1 i1")
    lib.snapshots.restype=None
    lib.build.argtypes=sig("int i4 u1 i4 i4 i1 i4 int i8 i4 i1 u1")
    lib.build.restype=ctypes.c_int64
    lib.score.argtypes=sig("int i8 i4 i4 i4 i1 i1 i1 i1 i4 i4 int i8 i4 i1 u1 i8 i4 f4")
    lib.score.restype=None
    return lib


def build():
    lib=kernel()
    terms=onefile(QUERY,"terms")
    active=np.unique(onefile(QUERY,"query_item"))
    active=active[active>=0]
    lookup=np.full(int(terms[-1])+1,-1,"i4")
    lookup[terms[active]]=active
    dptr=onefile(BANK,"demand-ptr")
    post=onefile(BANK,"demand-doc")
    n=len(onefile(BANK,"source-feed"))
    def store(name,dtype,shape):
        return np.lib.format.open_memmap(WORK/(name+".npy"),mode="w+",dtype=dtype,shape=shape)
    events=store("event-state","i1",(len(post),DIM))
    valid=store("event-valid","u1",(len(post),))
    shown=store("donor-state","i1",(n,DIM))
    recent=store("donor-recent","i4",(n,12))
    docmap=onefile(WORK,"docmap")
    emb=onefile(WORK,"train-item")
    total=0
    for ix,path in enumerate(raw_dir("train")):
        feed=onefile(path,"feed")
        docs=np.where(feed<len(docmap),docmap[np.minimum(feed,len(docmap)-1)],-1).astype("i4")
        lengths=onefile(path,"hlen")
        ids=onefile(path,"hid")
        indices=onefile(path,"hidx")
        total+=lib.build(len(docs),docs,lengths,ids,indices,emb,lookup,len(lookup),dptr,post,events,valid)
        use=docs>=0
        context=np.empty((len(feed),DIM),"i1")
        lib.snapshots(len(feed),lengths,ids,indices,emb,context)
        shown[docs[use]]=context[use]
        recent[docs[use]]=ids[use,:12]
        if (ix+1)%128==0: print("staged source shards",ix+1,total,flush=True)
    for arr in (events,valid,shown,recent):
        arr.flush()
    assert int(valid.sum())==total
    result=dict(people=n,terms=len(active),bank_item_buyer_edges=len(post),
                eligible_item_buyer_pre_states=total,people_with_hist_state=int((shown!=0).any(1).sum()))
    (HERE/"context-bank.json").write_text(json.dumps(result,indent=2)+"\n")


def query_context(split, wanted):
    lib=kernel()
    pcs=np.load(WORK/"pca.npz")
    bank=onefile(WORK,split+"-item")
    all_u=np.empty((len(wanted),DIM),"i1")
    all_h=np.empty_like(all_u)
    timestamp=np.empty(len(wanted),"i4")
    buyers=np.empty(len(wanted),"i4")
    filled=np.zeros(len(wanted),bool)
    assert np.all(np.diff(wanted)>0)
    for path in raw_dir(split):
        feed=onefile(path,"feed")
        ix=np.searchsorted(wanted,feed)
        keep=wanted[np.minimum(len(wanted)-1,ix)]==feed
        if not keep.any():continue
        target=ix[keep]
        assert not filled[target].any()
        current=project(onefile(path,"user")[keep],pcs["um"],pcs["ua"])
        state=np.empty_like(current)
        lib.snapshots(len(current),onefile(path,"hlen")[keep],onefile(path,"hid")[keep],
                      onefile(path,"hidx")[keep],bank,state)
        all_u[target],all_h[target]=current,state
        timestamp[target]=onefile(path,"timestamp")[keep]
        buyers[target]=onefile(path,"uid")[keep]
        filled[target]=True
    assert filled.all()
    return all_u,all_h,timestamp,buyers


def degrees(ptr,docs,timestamp,cut):
    length=np.diff(ptr)
    if timestamp.max()<cut:
        return length
    accepted=(timestamp[docs]<cut).astype("i4")
    prefix=np.r_[np.int64(0),np.cumsum(accepted,dtype="i8")]
    return np.diff(prefix[ptr])


def permutation(cut):
    sp=onefile(BANK,"shown-ptr")
    count=degrees(sp,onefile(BANK,"shown-doc"),onefile(BANK,"source-timestamp"),cut)
    cat=onefile(BANK,"category")
    active=np.unique(onefile(QUERY,"query_item"))
    active=active[active>=0]
    perm=np.full(len(count),-1,"i4")
    rng=np.random.default_rng(34634)
    # Exact category and exact number of displays, including zero. Exclude singletons.
    order=rng.permutation(active)
    order=order[np.lexsort((count[order],cat[order]))]
    boundaries=np.flatnonzero((np.diff(count[order])!=0)|(np.diff(cat[order])!=0))+1
    for values in np.split(order,boundaries):
        if len(values)>1:
            perm[values]=np.roll(values,len(values)//2)
    valid=perm>=0
    assert (np.flatnonzero(valid)!=perm[valid]).all()
    assert np.array_equal(count[valid],count[perm[valid]]) and np.array_equal(cat[valid],cat[perm[valid]])
    return perm


def calculate(qterms,offsets,users,context,cut,shuffle=None):
    lib=kernel()
    if shuffle is None:shuffle=permutation(cut)
    out=np.zeros((len(qterms),12),"f4")
    lib.score(len(users),offsets,qterms,onefile(QUERY,"terms"),shuffle,users,context,
              onefile(WORK,"donor-vector"),onefile(WORK,"donor-state"),onefile(WORK,"donor-recent"),
              onefile(BANK,"source-timestamp"),cut,onefile(BANK,"demand-ptr"),onefile(BANK,"demand-doc"),
              onefile(WORK,"event-state"),onefile(WORK,"event-valid"),onefile(BANK,"shown-ptr"),
              onefile(BANK,"shown-doc"),out)
    assert np.isfinite(out).all()
    return out


def validation():
    cols=["feed_id","item_id"]
    frame=pl.read_parquet(QUERY/"witness.parquet",columns=cols)
    groups=onefile(QUERY,"query_off")
    qterms=onefile(QUERY,"query_item").astype("i4",copy=False)
    ids=frame["feed_id"].to_numpy()[groups[:-1]]
    np.testing.assert_array_equal(frame["item_id"],onefile(QUERY,"terms")[qterms])
    u,h,t,uid=query_context("val",ids)
    assert t.min()>onefile(BANK,"source-timestamp").max()
    assert not np.intersect1d(uid[uid>0],onefile(BANK,"source-uid")).size
    shuffle=permutation(2**31-1)
    np.save(WORK/"val-shuffle.npy",shuffle)
    val=calculate(qterms,groups,u,h,2**31-1,shuffle)
    np.save(WORK/"val.npy",val)
    print("official feature rows",len(val),flush=True)


def source():
    from ..supervised_item_identity.trajectory_choice.intent_filter.fit import ROOT as trajectory
    tags=("late-same","late-diff","late-same-near","late-diff-near")
    groups=[np.load(trajectory/tag/"roster.npy") for tag in tags]
    feeds=np.unique(np.concatenate([z[:,2:4].flatten() for z in groups]))
    u,h,t,uid=query_context("train",feeds)
    earlier=onefile(BANK,"source-timestamp")<CUT
    assert t.min()>CUT and not np.intersect1d(uid,onefile(BANK,"source-uid")[earlier]).size
    terms=onefile(QUERY,"terms")
    active=np.zeros(len(terms),bool)
    active[onefile(QUERY,"query_item")]=True
    perm=permutation(CUT)
    stats=dict(queries=len(feeds),donors=int(earlier.sum()),older_buyer_overlap=0,
               max_bank_ts=int(onefile(BANK,"source-timestamp")[earlier].max()),earliest_query=int(t.min()))
    for tag,z in zip(tags,groups):
        ii=z[:,[0,1,1,0]].ravel()
        index=np.searchsorted(terms,ii).clip(max=len(terms)-1)
        qterms=np.where((terms[index]==ii)&active[index],index,-1).astype("i4")
        ix=np.searchsorted(feeds,z[:,2:4].ravel())
        np.testing.assert_array_equal(uid[ix],z[:,4:6].ravel())
        arr=calculate(qterms,np.arange(len(ix)+1,dtype="i8")*2,u[ix],h[ix],CUT,perm)
        np.save(WORK/(tag+".npy"),arr)
    (HERE/"source-bank.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["build","validation","source"])
    opts=parser.parse_args()
    {"build":build,"validation":validation,"source":source}[opts.mode]()
