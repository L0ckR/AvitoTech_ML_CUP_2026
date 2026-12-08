"""Source and official pre-impression candidate history, with shared per-feed storage."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import polars as pl

from ..dataset import CACHE
from ...sequential_transducer.data import ROOT as STAGE, RAW, vectors

HERE=Path(__file__).resolve().parent
WORK=CACHE/"trajectory-choice"
CATS=CACHE/"crossed-categories"
TAGS={
    "early-same":(CACHE/"complete-early-crossed-menu-examples.npz","same_order_roster"),
    "early-diff":(CATS/"early-all.npz","roster"),
    "late-same":(CACHE/"crossed-menu-examples.npz","all_roster"),
    "late-diff":(CATS/"late-all.npz","roster"),
    "late-same-near":(CACHE/"crossed-menu-examples.npz","nearby_same_order_roster"),
    "late-diff-near":(CATS/"late-near.npz","roster"),
}
ROW={"feed":("i4",()),"item":("i4",()),"cat":("i1",()),"ctx":("i4",()),"candvalid":("u1",()),
     "cvec":("i1",(128,)),"user_cos":("f4",()),"cos":("i1",(128,)),"match":("u1",(128,)),
     "pos":("i2",()),"size":("i4",()),"x":("f4",(5,)),"rank":("f4",(5,))}
GROUP={"feed_key":("i4",()),"uid":("i4",()),"time":("i4",()),"user":("i1",(128,)),"hlen":("u1",()),
       "history_id":("i4",(128,)),"history_cat":("i1",(128,)),"history_type":("i1",(128,)),
       "history_source":("i1",(128,)),"history_vector_valid":("u1",(128,))}


def load(name):
    folder=WORK/name
    if not (folder/"dataset.json").is_file():raise FileNotFoundError(folder/"dataset.json")
    return {p.stem:np.load(p,mmap_mode="r") for p in folder.glob("*.npy")}


def grab(p,k):
    return np.load(p/(k+".npy"),mmap_mode="r")


def filehash(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def native():
    source=HERE/"sequence.cpp";lib=WORK/f"sequence-{filehash(source)[:16]}.so"
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}.partial")
        subprocess.run(["g++","-O3","-march=native","-fPIC","-fopenmp","-shared",str(source),"-o",str(tmp)],check=True)
        os.replace(tmp,lib)
    dll=ctypes.CDLL(str(lib));dll.calculate.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*17
    dll.calculate.restype=None
    return dll


def catalog(split):
    folders=sorted((STAGE/split).glob("[0-9][0-9][0-9]"))
    assert len(folders)==(512 if split=="train" else 64)
    feed=np.concatenate([grab(p,"feed") for p in folders])
    assert len(feed)==len(np.unique(feed))
    part=np.full(feed.max()+1,-1,"i2");local=np.full(feed.max()+1,-1,"i4")
    for k,p in enumerate(folders):
        ff=grab(p,"feed");part[ff]=k;local[ff]=np.arange(len(ff),dtype="i4")
    return folders,part,local


def rows_in_segments(starts,sizes):
    absolute=np.repeat(starts-np.r_[0,sizes.cumsum(dtype="i8")[:-1]],sizes)
    return (absolute+np.arange(len(absolute))).astype("i4")


def key(f,i):
    return (f.astype("u8")<<np.uint64(32))|i.astype("u8")


def keys_for(name,folders):
    if name in TAGS:
        source,field=TAGS[name]
        with np.load(source) as z:roster=z[field]
        f=roster[:,[2,2,3,3]].ravel()
        ii=roster[:,[0,1,1,0]].ravel()
        return f,ii,roster
    f=np.concatenate([np.repeat(grab(p,"feed"),grab(p,"size")) for p in folders])
    ii=np.concatenate([grab(p,"iid") for p in folders])
    order=np.lexsort((ii,f))
    return f[order],ii[order],None


def bank_pointers(split):
    return vectors(split)


def audit_sample(name,arr,uf,part,local,bank):
    split="train" if name in TAGS else name
    src={int(Path(v).name.split("-")[1]):Path(v) for v in
        (json.loads(Path("/tmp/avito-prospective-choices/inventory.json").read_text()).values()
        if split=="train" else (RAW[split]/"impressions").glob("*.parquet"))}
    size=len(arr["item"]);rng=np.random.default_rng(18727)
    rows=np.sort(rng.choice(size,40,replace=False))
    # Always include groups with short or missing history and invalid candidate vectors when present.
    specials=[]
    for mask in (arr["hlen"][arr["ctx"]]==0,arr["candvalid"]==0,(arr["match"][:min(size,32768)]&2).any(axis=1)):
        hits=np.flatnonzero(mask)
        if len(hits):specials.append(int(hits[0]))
    rows=np.unique(np.r_[rows,specials]).astype("i4")
    max_cos=0.;same=0;exact=0;slots=0;n_raw=0
    for k in np.unique(part[arr["feed"][rows]]):
        selected=rows[part[arr["feed"][rows]]==k]
        sel=local[arr["feed"][selected]]
        fields=["feed_id","user_id","timestamp","item_id","category_id","item_id__embedding_idx","user_embedding",
                "history__item_id","history__category_id","history__event_type","history__event_source","history__item_id__embedding_idx"]
        if split=="train":fields+=["target","pos"]
        raw=pl.read_parquet(src[int(k)],columns=fields)[sel]
        n_raw+=1
        for r,d in zip(selected,raw.iter_rows(named=True),strict=True):
            g=arr["ctx"][r];hh=min(len(d["history__item_id"]),128);hid=d["history__item_id"][:hh]
            assert arr["feed"][r]==d["feed_id"]==uf[g] and arr["uid"][g]==d["user_id"] and arr["time"][g]==d["timestamp"]
            np.testing.assert_array_equal(arr["user"][g],d["user_embedding"])
            assert arr["hlen"][g]==hh
            for view,col in [("history_id","history__item_id"),("history_cat","history__category_id"),
                             ("history_type","history__event_type"),("history_source","history__event_source")]:
                np.testing.assert_array_equal(arr[view][g,:hh],d[col][:hh])
            it=int(arr["item"][r]);occ=d["item_id"].index(it)
            if split=="train":assert d["target"][occ]==(1 if r%2==0 else 0) and arr["pos"][r]==d["pos"][occ]
            assert arr["cat"][r]==d["category_id"][occ]
            cidx=d["item_id__embedding_idx"][occ];v=(bank[cidx] if cidx>=0 else np.zeros(128,"i1")).astype("f8")
            np.testing.assert_array_equal(arr["cvec"][r],v)
            cn=np.linalg.norm(v);assert bool(cn>0)==bool(arr["candvalid"][r])
            uu=np.array(d["user_embedding"],"f8");un=np.linalg.norm(uu)
            assert abs(arr["user_cos"][r]-(v@uu/max(cn*un,1)))<4e-8
            hidx=np.asarray(d["history__item_id__embedding_idx"][:hh],dtype="i4")
            hv=bank[np.maximum(hidx,0)].astype("f8");hv[hidx<0]=0
            hn=np.linalg.norm(hv,axis=1);valid=(hn>0)&(cn>0)
            np.testing.assert_array_equal(arr["history_vector_valid"][g,:hh],hn>0)
            cf=hv@v/np.maximum(1.,hn*cn)
            q=np.full(128,-128,"i1");q[:hh]=np.where(valid,np.rint(127*cf),-128).astype("i1")
            np.testing.assert_array_equal(q,arr["cos"][r])
            masks=np.zeros(128,"u1")
            masks[:hh]=(np.array(d["history__category_id"][:hh])==arr["cat"][r]).astype("u1")
            masks[:hh]|=((np.asarray(hid)==it)&(it>0)).astype("u1")*2
            np.testing.assert_array_equal(masks,arr["match"][r])
            same+=int((masks&1).sum()); exact+=int(((masks&2)>0).sum());slots+=int(valid.sum())
            if valid.any():max_cos=max(max_cos,float(np.max(abs(cf[valid]-q[:hh][valid]/127))))
    return dict(raw_files=n_raw,rows=len(rows),known_cosine_events=slots,same_category_events=same,
                exact_same_item_events=exact,maximum_quantization_error=max_cos)


def stage(name,threads,cat,bank,lib):
    folders,part,local=cat
    feed,item,roster=keys_for(name,folders)
    uf,ctx=np.unique(feed,return_inverse=True);ctx=ctx.astype("i4")
    if not np.all(part[uf]>=0):raise ValueError("unknown feed")
    path=WORK/name;path.mkdir(exist_ok=True,parents=True)
    order=np.argsort(ctx,kind="stable").astype("i4");sz=np.bincount(ctx,minlength=len(uf)).astype("i4")
    off=np.r_[np.int32(0),sz.cumsum(dtype="i4")]
    members=part[uf]
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        temp=Path(tmp)
        arrays={}
        for length,fields in [(len(feed),ROW),(len(uf),GROUP)]:
            for label,(dtype,shape) in fields.items():
                arrays[label]=np.lib.format.open_memmap(temp/(label+".npy"),mode="w+",dtype=dtype,shape=(length,*shape))
        arrays["feed"][:]=feed;arrays["item"][:]=item;arrays["ctx"][:]=ctx;arrays["feed_key"][:]=uf
        if roster is not None:np.save(temp/"roster.npy",roster)
        total=0;cosupport=0;exact=0
        for k,p in enumerate(folders):
            groups=np.flatnonzero(members==k);lf=local[uf[groups]]
            if not len(lf): continue
            actual_size=grab(p,"size")[lf];orig=grab(p,"offset")[lf]
            rr=rows_in_segments(orig,actual_size)
            all_keys=key(np.repeat(uf[groups],actual_size),grab(p,"iid")[rr])
            sort=np.argsort(all_keys); sorted_keys=all_keys[sort]
            outrows=order[rows_in_segments(off[groups],sz[groups])]
            target=key(feed[outrows],item[outrows])
            at=np.searchsorted(sorted_keys,target)
            if not np.all(at<len(sorted_keys)) or not np.array_equal(sorted_keys[at],target):
                raise ValueError(f"key mismatch in {name} {k}")
            selected=rr[sort[at]]
            idx=grab(p,"idx")[selected];catdata=grab(p,"cat")[selected]
            itemdata=item[outrows];bs=len(idx)
            if roster is not None:
                np.testing.assert_array_equal(grab(p,"target")[selected],(outrows%2==0).astype("i1"))
            for slot,orig_name in [("uid","uid"),("time","timestamp"),("user","user"),("hlen","hlen"),
                       ("history_id","hid"),("history_cat","hcat"),("history_type","htype"),("history_source","hsource")]:
                arrays[slot][groups]=grab(p,orig_name)[lf]
            lengths=np.repeat(actual_size,sz[groups]);arrays["size"][outrows]=lengths
            arrays["cat"][outrows]=catdata;arrays["pos"][outrows]=grab(p,"pos")[selected]
            arrays["x"][outrows]=grab(p,"x")[selected];arrays["rank"][outrows]=grab(p,"rank2")[selected].astype("f4")/(2*lengths.astype("f4")[:,None])
            cos=np.empty((bs,128),"i1");match=np.empty((bs,128),"u1")
            hv=np.empty((len(groups),128),"u1");cv=np.empty(bs,"u1");vec=np.empty((bs,128),"i1");uc=np.empty(bs,"f4")
            sizes=np.r_[np.int32(0),sz[groups].cumsum(dtype="i4")]
            inputs=[lf,sizes,*[grab(p,field) for field in ("hlen","user","hidx","hid","hcat")],
                    bank,idx,itemdata,catdata,cos,match,hv,cv,vec,uc]
            assert all(a.flags.c_contiguous for a in inputs)
            lib.calculate(len(groups),threads,*[a.ctypes.data for a in inputs])
            arrays["cos"][outrows]=cos;arrays["match"][outrows]=match
            arrays["history_vector_valid"][groups]=hv;arrays["candvalid"][outrows]=cv
            arrays["cvec"][outrows]=vec;arrays["user_cos"][outrows]=uc
            total+=bs;cosupport+=int((cos!=-128).sum());exact+=int(((match&2)>0).sum())
            if (k+1)%128==0:print(name,k+1,total,flush=True)
        assert total==len(item)
        if roster is not None:
            np.testing.assert_array_equal(arrays["uid"][ctx].reshape(-1,4),roster[:,[4,4,5,5]])
        else:
            official_keys=key(feed,item)
            assert np.all(official_keys[1:]>official_keys[:-1])
        audit=audit_sample(name,arrays,uf,part,local,bank)
        files={}
        for n,a in arrays.items():a.flush()
        for f in temp.glob("*.npy"):
            a=np.load(f,mmap_mode="r")
            files[f.stem]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=filehash(f))
            os.replace(f,path/f.name)
        output=dict(set=name,rows=len(feed),feeds=len(uf),quadruples=None if roster is None else len(roster),
                    supported_cosine_events=cosupport,exact_item_occurrences=exact,raw_audit=audit,files=files)
        for dst in (path/"dataset.json",HERE/f"dataset-{name}.json"):
            t=dst.with_suffix(".partial");t.write_text(json.dumps(output,indent=2)+"\n");os.replace(t,dst)
        print(name,"DONE",len(feed),len(uf),audit,flush=True)


def main():
    q=argparse.ArgumentParser();q.add_argument("--group",choices=["source","val","test",*TAGS],required=True)
    q.add_argument("--threads",default=4,type=int);arg=q.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    tags=list(TAGS) if arg.group=="source" else [arg.group]
    split="train" if tags[0] in TAGS else tags[0]
    cat=catalog(split);bank=bank_pointers(split);dll=native()
    for name in tags:
        stage(name,arg.threads,cat,bank,dll)

if __name__=="__main__":main()
