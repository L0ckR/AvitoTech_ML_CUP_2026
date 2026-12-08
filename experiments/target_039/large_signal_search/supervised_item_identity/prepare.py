"""Phase-specific item dictionary, buyer whitening and exposure-only audience means."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .dataset import CACHE, HERE, SLATES, Shard

CUTOFF = 1789689600
WIDTH = 64


def atomic_array(path, array):
    partial=path.with_suffix(".partial")
    with partial.open("wb") as f:
        np.save(f,array,allow_pickle=False)
    partial.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def protected():
    earlier=[]
    for i in range(512):
        path=SLATES/"train"/f"{i:03d}"
        t=np.load(path/"timestamp.npy",mmap_mode="r")
        u=np.load(path/"uid.npy",mmap_mode="r")
        earlier.append(u[(t<CUTOFF)&(u>0)])
    early=np.unique(np.concatenate(earlier))
    excluded=np.unique(np.concatenate([np.load(p,mmap_mode="r") for split in ("val","test")
                   for p in sorted((SLATES/split).glob("[0-9][0-9][0-9]/uid.npy"))]))
    excluded=excluded[excluded>0]
    assert len(excluded)==40956
    return early,excluded


def prepare_whitening(users, active):
    selected=np.sort(np.random.default_rng(782397).choice(active,min(len(active),131072),replace=False))
    array=users[selected].astype("f8")
    array/=np.linalg.norm(array,axis=1,keepdims=True).clip(1)
    mean=array.mean(0)
    array-=mean
    cov=array.T@array/len(array)
    ev,vec=np.linalg.eigh(cov)
    # A stable sign convention for reproduction on different BLAS implementations.
    v=vec[:,-WIDTH:][:,::-1]
    v=v*np.sign(v[np.argmax(abs(v),axis=0),np.arange(WIDTH)])
    regularizer=.05*ev.mean()
    projection=v/np.sqrt(ev[-WIDTH:][::-1]+regularizer)
    return mean.astype("f4"),np.ascontiguousarray(projection,dtype="f4"),selected,float(regularizer)


def project(user, mean, projection):
    u=user.astype("f4")
    u/=np.linalg.norm(u,axis=1,keepdims=True).clip(1)
    return np.ascontiguousarray((u-mean)@projection,dtype="f4")


def native():
    src=HERE/"audience.cpp"
    lib=CACHE/f"audience-{file_hash(src)[:12]}.so"
    if not lib.exists():
        tmp=lib.with_suffix(".partial")
        subprocess.run(["g++","-O3","-march=native","-shared","-fPIC",str(src),"-o",str(tmp)],check=True)
        tmp.replace(lib)
    dll=ctypes.CDLL(str(lib))
    ptr=ctypes.c_void_p
    dll.accumulate.argtypes=[ctypes.c_int32,ptr,ptr,ptr,ptr,ctypes.c_int32,ptr,ptr,ptr]
    dll.accumulate.restype=ctypes.c_int64
    return dll


def phase(name, excluded, early, holdrows, data):
    full=name=="full"
    folder=CACHE/name
    folder.mkdir(exist_ok=True)
    fitrows=(np.arange(len(data["ctx"]),dtype="i4") if full else
             np.flatnonzero(data["time"][data["ctx"]]<CUTOFF).astype("i4"))
    active=np.unique(data["ctx"][fitrows])
    if not full:
        assert len(np.intersect1d(data["uid"][active],data["uid"][data["ctx"][holdrows]]))==0
    items=(data["item"] if full else np.union1d(data["pos"][fitrows],data["neg"][fitrows]))
    lookup=np.full(int(items.max())+1,-1,"i4")
    lookup[items]=np.arange(len(items),dtype="i4")
    mean,projection,sample,reg=prepare_whitening(data["user"],active)
    dll=native()
    sums=np.zeros((len(items),WIDTH),"f4")
    count=np.zeros(len(items),"i4")
    positive_links=[]
    rng=np.random.default_rng(432834)
    verify_ids=np.sort(rng.choice(items,min(32,len(items)),replace=False))
    verify_map=np.full(len(lookup),-1,"i1")
    verify_map[verify_ids]=np.arange(len(verify_ids))
    verify_sums=np.zeros((len(verify_ids),WIDTH),"f8")
    verify_count=np.zeros(len(verify_ids),"i8")
    seen_rows=0; seen_feeds=0; observations=0
    first=2**31; last=0
    for number in range(512):
        s=Shard("train",number)
        ok=(s.uid>0)&~np.isin(s.uid,excluded)
        if not full:
            ok&=s.timestamp<CUTOFF
        allowed=np.ascontiguousarray(ok,dtype="u1")
        projected=project(s.user,mean,projection)
        args=[a.ctypes.data for a in (s.offset,s.iid,allowed,lookup)]
        ptrs=[a.ctypes.data for a in (projected,sums,count)]
        observations+=dll.accumulate(len(s),*args,len(lookup),*ptrs)
        seen_feeds+=int(ok.sum()); seen_rows+=int(s.size[ok].sum())
        first=min(first,int(s.timestamp[ok].min()));last=max(last,int(s.timestamp[ok].max()))
        if not full:
            pos=np.flatnonzero(s.target==1)
            owner=np.searchsorted(s.offset[1:],pos,side="right")
            iid=s.iid[pos]
            keep=ok[owner]&(iid>0)
            positive_links.append(np.unique((iid[keep].astype("i8")<<32)|s.uid[owner[keep]].astype("i8")))
        # Independent NumPy reaggregation of every appearance of fixed sample IDs.
        chosen=verify_map[s.iid.clip(0,len(lookup)-1)]
        rr=np.flatnonzero((chosen>=0)&(s.iid>0)&(s.iid<len(lookup)))
        owner=np.searchsorted(s.offset[1:],rr,side="right")
        rr,owner=rr[ok[owner]],owner[ok[owner]]
        np.add.at(verify_sums,chosen[rr],projected[owner])
        np.add.at(verify_count,chosen[rr],1)
        if (number+1)%128==0:
            print(name,number+1,observations,flush=True)
    assert observations==count.sum() and (count>0).all()
    ix=lookup[verify_ids]
    assert np.array_equal(verify_count,count[ix])
    err=float(np.max(np.abs(verify_sums/verify_count[:,None] - sums[ix]/count[ix,None])))
    assert err < 1e-4,err
    if full:
        positive_item=np.load(CACHE/"all_positive_item.npy",mmap_mode="r")
        degrees=np.load(CACHE/"all_positive_degree.npy",mmap_mode="r")
    else:
        links=np.unique(np.concatenate(positive_links))
        positive_item,degrees=np.unique((links>>32).astype("i4"),return_counts=True)
    at=np.searchsorted(positive_item,items).clip(0,len(positive_item)-1)
    npos=np.where(positive_item[at]==items,degrees[at],0).astype("i4")
    assert (npos>=0).all() and np.all(npos<=count)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp=Path(temp)
        files={}
        for key,a in [("item",items),("mean",mean),("projection",projection),("exposure",count),
                    ("npos",npos),("fitrows",fitrows),("pca-feeds",sample)]:
            np.save(tmp/(key+".npy"),a,allow_pickle=False)
        result=np.lib.format.open_memmap(tmp/"audience.npy",mode="w+",dtype="f2",shape=sums.shape)
        for i in range(0,len(items),65536):
            block=slice(i,i+65536)
            result[block]=sums[block]/count[block,None].astype("f4")
            assert np.isfinite(result[block]).all()
        result.flush();del result
        for f in tmp.glob("*.npy"):
            arr=np.load(f,mmap_mode="r")
            files[f.stem]=dict(sha256=file_hash(f),shape=list(arr.shape),dtype=str(arr.dtype))
            f.replace(folder/f.name)
    metadata=dict(phase=name,cutoff=CUTOFF,source_shards=512,known_valtest_buyers_excluded=len(excluded),
                  known_buyers_any_train_before_cutoff=len(early),fit_pairs=len(fitrows),fit_feeds=len(active),
                  fit_buyers=len(np.unique(data["uid"][active])),available_source_hold_pairs=len(holdrows),
                  exposure_feeds=seen_feeds,exposure_source_rows=seen_rows,exposure_observations=observations,
                  min_timestamp=first,max_timestamp=last,unique_fit_items=len(items),pca_sample_feeds=len(sample),
                  pca_regularizer=reg,npos_histogram={str(k):int((npos>=k).sum()) for k in [1,2,5]},
                  independent_numpy_check=dict(items=len(verify_ids),appearances=int(verify_count.sum()),
                                               maximum_mean_coordinate_error_before_float16=err),
                  files=files)
    for path in [folder/"prepare.json", HERE/f"prepare-{name}.json"]:
        pending=path.with_suffix(".partial");pending.write_text(json.dumps(metadata,indent=2)+"\n");pending.replace(path)
    print(name,{k:v for k,v in metadata.items() if k!="files"},flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",nargs="+",choices=("early","full"),default=["early","full"]);args=p.parse_args()
    data={k:np.load(CACHE/(k+".npy"),mmap_mode="r") for k in ("time","uid","user","item","pos","neg","ctx")}
    early,excluded=protected()
    ids=data["ctx"]
    held=(data["time"]>=CUTOFF)&~np.isin(data["uid"],early)
    holdrows=np.flatnonzero(held[ids]).astype("i4")
    atomic_array(CACHE/"early-buyers.npy",early)
    atomic_array(CACHE/"holdrows.npy",holdrows)
    assert len(holdrows)>0 and data["time"][ids[holdrows]].min()>=CUTOFF
    print("Hold",len(holdrows),"unique early buyers",len(early),flush=True)
    for tag in args.phase:
        phase(tag,excluded,early,holdrows,data)


if __name__=="__main__":
    main()
