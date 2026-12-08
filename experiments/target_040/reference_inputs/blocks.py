"""Build compact chronological blocks of in-slate, history and donor features for a CPU ranker."""
import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.features import feed_context as ctx
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.paths import path

from ..donors import DonorIndex, NAMES as DONOR_NAMES
from experiments.target_039.large_signal_search.retrieved_history_ranker import domain
from neural_prepare import write_json

BLOCK = 2048
ROOT = Path(".cache/target040/reference-inputs/blocks")
THREE = ("cos_user","max_history","centrality")
NUMERIC = tuple(f"f{i}" for i in range(1,6))
NAMES = (*NUMERIC, *(n+"_rank" for n in NUMERIC), *(n+"_z" for n in NUMERIC),
         *THREE, *FEED_CONTEXT_INPUTS, *DONOR_NAMES, "log_size","log_history","anonymous",
         "candidate_missing","same_category_slate","history_category_8","history_category_32","history_category_256")


def order(count, split):
    ids=np.arange((count+BLOCK-1)//BLOCK)
    return np.random.default_rng(73591).permutation(ids) if split=="train" else ids


class Query(SimpleNamespace):
    def __len__(self):
        return len(self.uid)


class Source:
    def __init__(self, split):
        self.split = split
        self.feeds = flatten.read_feeds(split)
        self.coff,self.n,self.hoff,self.h = flatten.feed_layout(self.feeds)
        self.bank = flatten.read_item_embeddings(split)
        self.arrays = {}
        self.donors = DonorIndex()
        self.base = ROOT/split
        self.base.mkdir(parents=True,exist_ok=True)

    def values(self,name,rows):
        if name not in self.arrays:
            self.arrays[name] = flatten.read_flat(self.split,name)
        return self.arrays[name][rows]

    def ranges(self,block):
        lo,hi = int(block)*BLOCK, min((int(block)+1)*BLOCK,len(self.n))
        if not 0<=lo<hi<=len(self.n):
            raise ValueError("Invalid chronological block")
        return (slice(lo,hi),slice(int(self.coff[lo]),int(self.coff[hi-1]+self.n[hi-1])),
                slice(int(self.hoff[lo]),int(self.hoff[hi-1]+self.h[hi-1])))

    def compute(self,block):
        fr,cr,hr = self.ranges(block)
        n,h = self.n[fr],self.h[fr]
        co,ho = self.coff[fr]-cr.start,self.hoff[fr]-hr.start
        ci,hi = self.values("cand_emb_idx",cr).astype("i8"),self.values("hist_emb_idx",hr).astype("i8")
        user,et = self.values("user_emb",fr),self.values("hist_event_type",hr)
        f = np.column_stack([self.values("cand_"+name,cr) for name in NUMERIC])
        group = np.repeat(np.arange(len(n),dtype="i4"),n)
        numeric = pl.DataFrame(f,schema=list(NUMERIC),orient="row").with_columns(pl.Series("g",group))
        rank2 = numeric.select([(pl.col(k).fill_nan(None).rank("average").over("g")*2).fill_null(0).cast(pl.UInt16) for k in NUMERIC]).to_numpy(order="c")
        mean = numeric.select([pl.col(k).fill_nan(None).mean().over("g") for k in NUMERIC]).to_numpy()
        std = numeric.select([pl.col(k).fill_nan(None).std(ddof=0).over("g") for k in NUMERIC]).to_numpy()
        base = np.empty((len(ci),3),"f4")
        ctx._base_similarity(co,n,ho,h,ci,hi,user,self.bank,base)
        near = np.empty((len(ci),len(ctx.NEIGHBOUR_NAMES)),"f4")
        ctx._neighbours(co,n,ho,h,ci,hi,self.bank,user,base[:,0].copy(),base[:,1].copy(),f[:,0].copy(),near)
        context = dict(zip(ctx.NEIGHBOUR_NAMES,near.T,strict=True))
        all_events=np.ones(len(et),bool)
        for kind,mask in (("all",all_events),("type1",et==1)):
            hard=np.empty((len(ci),len(ctx.HARD_NAMES)),"f4")
            ctx._hard_competition(co,n,ho,h,ci,hi,mask,self.bank,ctx.HARD_ITEMS,ctx.HARD_DECAY,hard)
            if kind=="all":
                context.update(zip(ctx.HARD_NAMES,hard.T,strict=True))
            else:
                context[ctx.HARD_TYPE1_NAME]=hard[:,ctx.HARD_NAMES.index("ctx_hn_rrw")]
        for name,(depth,decay,tau,event) in ctx.SOFT_SETTINGS.items():
            mass,mutual = [np.empty(len(ci),"f4") for _ in range(2)]
            ctx._soft_competition(co,n,ho,h,ci,hi,all_events if event==0 else et==event,self.bank,
                                  depth,decay,tau,mass,mutual)
            context[name]=mass
            if name=="ctx_hs_t10":
                context[ctx.MUTUAL_NAME]=mutual
        uid = self.feeds["user_id"].to_numpy()[fr]
        cats,hcats = self.values("cand_category_id",cr).astype("i4"),self.values("hist_category_id",hr)
        history_ids = self.values("hist_item_id",hr)
        anchors = np.zeros((len(n),32),"i4")
        history_vector = np.zeros((len(n),128),"f4")
        category_counts = np.zeros((4,len(ci)),"f4")
        for idx,(a,m,b,length) in enumerate(zip(co,n,ho,h,strict=True)):
            c = cats[a:a+m]
            category_counts[0,a:a+m]=np.bincount(c,minlength=128)[c]/m
            for j,limit in enumerate((8,32,256),1):
                observed=hcats[b:b+min(limit,length)]
                if len(observed):
                    category_counts[j,a:a+m]=np.bincount(observed,minlength=128)[c]/len(observed)
            k=min(32,length)
            anchors[idx,:k]=history_ids[b:b+k]
            recent=hi[b:b+k]
            valid=recent>=0
            if valid.any():
                v=self.bank[recent[valid]].astype("f4")
                v/=np.linalg.norm(v,axis=1,keepdims=True).clip(1e-6)
                weights=(.93**np.flatnonzero(valid)).astype("f4")
                history_vector[idx]=(v*weights[:,None]).sum(0)/weights.sum()
        stub=Query(split=self.split,part=int(block),timestamp=self.feeds["timestamp"].to_numpy()[fr],
                             uid=uid,offset=np.r_[co,np.int64(len(ci))],iid=self.values("cand_item_id",cr),hid=anchors)
        donor=self.donors.for_shard(stub,cache=False)
        if self.split=="train":
            stub.feed=self.feeds["feed_id"].to_numpy()[fr]
            stub.size,stub.pos,stub.cat,stub.idx,stub.x,stub.rank2=n,self.values("cand_pos",cr),cats,ci,f,rank2
            p=domain.exploration(stub)
        else:
            p=np.ones(len(n),"f4")
        matrix=np.column_stack([f,rank2/(2*n[group,None]),(f-mean)/np.maximum(std,1e-6),base,
                                *[context[name] for name in FEED_CONTEXT_INPUTS],donor,
                                np.log(n[group]),np.log1p(h[group]),uid[group]==0,ci<0,*category_counts])
        matrix=np.nan_to_num(matrix,nan=0,posinf=10,neginf=-10).clip(-10,10).astype("f2")
        if matrix.shape!=(len(ci),len(NAMES)):
            raise ValueError("Unexpected compact feature dimensions")
        return matrix,history_vector.astype("f2"),p

    def cache(self,block):
        dst=self.base/f"{block:04d}.npz"
        with dst.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not dst.exists():
                matrix,history,p=self.compute(block)
                tmp=dst.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez(stream,features=matrix,history=history,exploration=p)
                tmp.replace(dst)
        return dst


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split",required=True,choices=("val","test","train"))
    ap.add_argument("--count",type=int)
    ap.add_argument("--threads",type=int,default=4)
    a=ap.parse_args()
    nb.set_num_threads(a.threads)
    domain.CACHE=ROOT/"policy"
    source=Source(a.split)
    selected=order(len(source.n),a.split)[:a.count]
    for k,block in enumerate(selected,1):
        source.cache(int(block))
        print(a.split,k,len(selected),int(block),flush=True)
    write_json(source.base/f"complete-{len(selected)}.json",dict(blocks=selected.tolist(),names=list(NAMES)))
