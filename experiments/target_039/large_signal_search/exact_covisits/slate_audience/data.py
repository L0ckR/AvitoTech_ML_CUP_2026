"""Build independent-buyer edges inside each candidate slate. No targets enter the graph."""
import argparse
import ctypes
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from ..release import features
from ..recent.data import WORK as RECENT
from ...target_guided_updates.evaluate import digest
from ...witness_choice.stage import WORK as CHOICE

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-slate-audience")
EDGES=np.dtype([("i","<i4"),("j","<i4"),("w","<f4"),("p","<f4")])


def load(root,name):
    return np.load(root/(name+".npy"),mmap_mode="r")


def production_index():
    src=CHOICE/"production"
    out=WORK/"source-index"; out.mkdir(parents=True,exist_ok=True)
    counts=np.fromfile(src/"counts.bin","i4").reshape(-1,3)
    cand=np.memmap(src/"cand.bin","i4",mode="r").reshape(-1,3)[:,0]
    history=np.memmap(src/"hist.bin","i4",mode="r").reshape(-1,7)[:,0]
    assert counts[:,1].sum()==len(cand) and counts[:,2].sum()==len(history)
    terms=np.unique(np.r_[cand[cand>0],history[history>0]])
    features.index(out,terms)
    for name,ids in (("query_item",cand),("history",history)):
        idx=np.searchsorted(terms,ids).astype("i4")
        valid=ids>0;assert np.array_equal(terms[idx[valid]],ids[valid])
        idx[~valid]=-1;features.atomic(out/(name+".npy"),idx)
    for j,name in ((1,"query_off"),(2,"hist_off")):
        features.atomic(out/(name+".npy"),np.r_[0,counts[:,j].cumsum(dtype="i8")])
    ro=pl.read_parquet(src/"roster.parquet").sort("feed_id")
    donors=pl.read_parquet(features.SHARED/"donors.parquet").sort("doc")
    assert np.array_equal(ro["user_id"],counts[:,0]) and donors["timestamp"].max()<ro["timestamp"].min()
    blocked=ro.join(donors.select("user_id","doc"),on="user_id",how="left",maintain_order="left",validate="1:1")
    features.atomic(out/"excluded_doc.npy",blocked["doc"].fill_null(-1).cast(pl.Int32).to_numpy())
    return out


def stage(split,bank):
    WORK.mkdir(exist_ok=True)
    if split=="source":
        assert bank=="old"
        idx=WORK/"source-index"
        if not (idx/"excluded_doc.npy").exists(): idx=production_index()
    else: idx=features.OUT[split] if bank=="old" else RECENT/split
    n_docs=1941461 if bank=="old" else 667650
    ptr,doc=load(idx,"indptr"),load(idx,"docs")
    assert ptr[-1]==len(doc) and doc.min()>=0 and doc.max()<n_docs
    ip,hp,c,h,blocked=[load(idx,k) for k in ("query_off","hist_off","query_item","history","excluded_doc")]
    assert len(ip)==len(hp)==len(blocked)+1 and ip[-1]==len(c) and hp[-1]==len(h)
    src=HERE/"network.cpp"; lib=WORK/("network-"+digest(src)[:14]+".so")
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared",str(src),"-o",str(tmp)],check=True)
        tmp.replace(lib)
    fun=ctypes.CDLL(str(lib)).network
    arr=np.ctypeslib.ndpointer; fun.restype=ctypes.c_int
    fun.argtypes=([ctypes.c_int,ctypes.c_int]+[arr(dtype=z,flags="C_CONTIGUOUS") for z in ("i8","i4","i8","i4","i8","i4","i4")]
                  +[ctypes.c_char_p,arr(dtype="f4",flags="C_CONTIGUOUS")])
    key=f"{split}-{bank}"
    tmp=WORK/(key+".partial"); final=WORK/(key+".bin"); meta=np.zeros((len(c),2),"f4")
    if fun(len(blocked),n_docs,ip,c,hp,h,ptr,doc,blocked,os.fsencode(tmp),meta): raise OSError(tmp)
    tmp.replace(final);features.atomic(WORK/(key+".npy"),meta)
    edge=np.memmap(final,mode="r",dtype=EDGES)
    assert (edge["i"]<edge["j"]).all() and (edge["p"]<=edge["w"]+1.e-4).all() and (edge["w"]>0).all()
    if split!="source":
        flag=np.fromfile(idx/"flags.bin","u1").reshape(-1,2)[:,0]
        np.testing.assert_array_equal(meta[:,1]>0,flag)
    result=dict(split=split,bank=bank,feeds=len(blocked),rows=len(c),edges=len(edge),
                personal_edges=int((edge["p"]>0).sum()),self_excluded_queries=int((blocked>=0).sum()),
                keys_sha256=digest(idx/"query_item.npy"),edge_sha256=digest(final))
    (HERE/(key+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=("val","test","source"));p.add_argument("bank",choices=("old","recent"))
    args=p.parse_args();stage(args.split,args.bank)
