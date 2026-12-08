"""Replay the ordinary-impression nuisance covariates and stage-specific donor strata."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from .check import ROOT,HERE,read
from ...sequential_transducer.data import vectors


def production():
    source=sorted(Path(v) for v in json.loads(Path("/tmp/avito-prospective-choices/inventory.json").read_text()).values())
    feed=read(ROOT,"feed");ctx=read(ROOT,"ctx"); order=np.argsort(feed);sf=feed[order]
    pair_ends=np.searchsorted(ctx,np.arange(len(feed))+1)
    pair_starts=np.r_[0,pair_ends[:-1]]
    pos,neg=[read(ROOT,x) for x in ("pos","neg")]
    bank=vectors("train"); recorded=read(ROOT,"nuisance")
    err=np.zeros(11,"f8")
    checked=0
    for part in range(0,512,32):
        d=pl.read_parquet(source[part],columns=["feed_id","item_id","pos","item_id__embedding_idx","user_embedding",*[f"f{i}" for i in range(1,6)]])
        f=d["feed_id"].to_numpy();ix=np.searchsorted(sf,f).clip(0,len(sf)-1)
        ok=np.flatnonzero(sf[ix]==f)
        rng=np.random.default_rng(991033+part)
        sel=rng.choice(ok,20,replace=False)
        for row,raw in zip(sel,d[sel].iter_rows(named=True),strict=True):
            g=order[ix[row]]; pair=int(rng.integers(pair_starts[g],pair_ends[g]))
            p=raw["item_id"].index(int(pos[pair])); n=raw["item_id"].index(int(neg[pair]))
            ip,in_=raw["pos"][p],raw["pos"][n]
            u=np.asarray(raw["user_embedding"],dtype="f8")
            def score(j):
                idx=raw["item_id__embedding_idx"][j]
                if idx<0:return 0.
                v=bank[idx].astype("f8")
                return v@u/(max(1,np.linalg.norm(v))*max(1,np.linalg.norm(u)))
            x=np.array([np.float32(raw[f"f{i}"][p])-np.float32(raw[f"f{i}"][n]) for i in range(1,6)]).astype("f2").astype("f8")*4
            other=[np.log1p(ip)-np.log1p(in_),1/np.log2(ip+2)-1/np.log2(in_+2),(ip-in_)/len(raw["pos"]),
                   int(ip<3)-int(in_<3),int(ip<10)-int(in_<10),8*(score(p)-score(n))]
            err=np.maximum(err,abs(np.r_[x,other]-recorded[pair]));checked+=1
    assert max(err)<5e-6
    return dict(raw_pairs=checked,original_train_shards=16,maximum_error_each_nuisance_coordinate=err.tolist())


def sham(phase):
    fol=ROOT/phase;items,rows,donor,exposure,npos=[read(fol,x) for x in ("item","fitrows","sham","exposure","npos")]
    r=read(ROOT,"cat")[rows]
    pp=np.searchsorted(items,read(ROOT,"pos")[rows]);nn=np.searchsorted(items,read(ROOT,"neg")[rows])
    mincat=np.full(len(items),127,"i1");maxcat=np.zeros(len(items),"i1");assigned=np.full(len(items),-1,"i1")
    for ix in (pp,nn):
        np.minimum.at(mincat,ix,r);np.maximum.at(maxcat,ix,r);assigned[ix]=r
    def bin_index(a):
        b=np.asarray(a,dtype="i8");ok=b>=5
        b=b.copy();b[ok]=3+np.floor(np.log2(b[ok])).astype("i8")
        return b
    comps=[assigned,bin_index(npos),bin_index(np.bincount(pp,minlength=len(items))),
           bin_index(np.bincount(nn,minlength=len(items))),np.floor(np.log2(exposure.astype("f8"))).astype("i4")]
    for col in comps: assert np.array_equal(col,col[donor])
    assert np.unique(donor).size==len(items)
    return dict(phase=phase,items=len(items),raw_ID_had_multiple_categories=int((mincat!=maxcat).sum()),
            matched_assigned_category=True,matched_all_five_strata=True,bijective=True,
            unchanged_all=int((donor==np.arange(len(items))).sum()),
            unchanged_active=int(((donor==np.arange(len(items)))&(npos>0)).sum()))
if __name__=="__main__":
    out=dict(nuisance=production(),sham=[sham(k) for k in ("early","full")])
    (HERE/"inputs.json").write_text(json.dumps(out,indent=2)+"\n");print(out,flush=True)
