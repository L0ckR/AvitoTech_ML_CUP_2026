"""Losslessly store a future target item as its offset within the official 256-event snapshot."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import numba as nb
import numpy as np
import torch
from avito_ranker.features.trajectory_encoder.files import corpus_dir
from avito_ranker.paths import root
from .hot_arrays import active_file, stamp


NAMES=("seq_off","tok_item","tgt_new","tgt_fe","tgt_fe_multi")


@nb.njit(inline="always")
def find_slot(keys,item):
    at=(int(item)*2654435761)&(len(keys)-1)
    while keys[at]!=-1 and keys[at]!=item:
        at=(at+1)&(len(keys)-1)
    return at


@nb.njit(cache=True,parallel=True)
def encode(off,items,new,fe,opens,packed):
    invalid=np.zeros(len(off)-1,np.bool_)
    for s in nb.prange(len(off)-1):
        a,b=off[s],off[s+1]
        if b-a>256:
            invalid[s]=True
            continue
        capacity=2
        while capacity<2*(b-a):
            capacity*=2
        keys=np.full(capacity,-1,np.int32)
        positions=np.zeros(capacity,np.int16)
        for pos in range(b-1,a-1,-1):
            if opens[pos,0]!=fe[pos]:
                invalid[s]=True
            for k in range(5):
                item=new[pos] if k==0 else opens[pos,k-1]
                if item==-1:
                    packed[pos,k]=0
                else:
                    at=find_slot(keys,item)
                    delta=int(positions[at])-(pos-a)
                    if keys[at]!=item or not 1<=delta<=255 or items[pos+delta]!=item:
                        invalid[s]=True
                    else:
                        packed[pos,k]=delta
            at=find_slot(keys,items[pos])
            keys[at]=items[pos]
            positions[at]=pos-a
    return invalid


def location(folder):
    return root()/"encoder-lookups"/folder.name/"relative-targets.npy"


def checked(folder):
    target=location(folder)
    proof=target.with_suffix(".json")
    if not proof.exists():
        return None
    record=json.loads(proof.read_text())
    if record["sources"]!=[stamp(folder/(k+".npy")) for k in NAMES] or record["target"]!=stamp(target):
        raise ValueError(f"Packed corpus changed: {folder}")
    return target


def build(corpus):
    folder=corpus_dir(corpus)
    target=location(folder)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if checked(folder):
            report(corpus,json.loads(target.with_suffix(".json").read_text()))
            return
        sources=[folder/(k+".npy") for k in NAMES]
        initial=[stamp(p) for p in sources]
        off,items,new,fe,opens=[np.load(active_file(p),mmap_mode="r") for p in sources]
        if opens.shape!=(len(items),4) or off[-1]!=len(items):
            raise ValueError("Invalid native target shape")
        pending=target.with_suffix(".partial")
        result=np.lib.format.open_memmap(pending,mode="w+",dtype=np.uint8,shape=(len(items),5))
        positive=np.zeros(5,np.int64)
        t=monotonic()
        for start in range(0,len(off)-1,8192):
            stop=min(len(off)-1,start+8192)
            lo,hi=off[start],off[stop]
            span=slice(lo,hi)
            failures=encode(off[start:stop+1]-lo,items[span],new[span],fe[span],opens[span],result[span])
            if failures.any():
                raise ValueError(f"Target outside its own future history in sequence {start+np.flatnonzero(failures)[0]}")
            positive+=np.count_nonzero(result[span],axis=0)
            if stop%262144==0 or stop==len(off)-1:
                print(corpus,stop,len(off)-1,"verified sequences",flush=True)
        result.flush()
        test_tokens=[items]+[np.load(active_file(folder/(k+".npy")),mmap_mode="r") for k in ("tok_et","tok_es")]
        samples=check_gathers(off,test_tokens,result,new,fe,opens)
        del result
        with pending.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if initial!=[stamp(p) for p in sources]:
            raise ValueError("Target inputs changed while packing")
        pending.replace(target)
        record=dict(sources=initial,target=stamp(target),sha256=digest,sequences=len(off)-1,events=len(items),
                    nonmissing=positive.tolist(),verified_batch_positions=samples,seconds=round(monotonic()-t,2))
        proof=target.with_suffix(".json")
        pending_proof=proof.with_suffix(".pending")
        pending_proof.write_text(json.dumps(record,indent=2)+"\n")
        pending_proof.replace(proof)
        report(corpus,record)
        print(corpus,record["events"],digest,flush=True)


def report(corpus,record):
    name="all" if corpus=="no_test" else corpus
    data={k:record[k] for k in ("sha256","sequences","events","nonmissing","verified_batch_positions","seconds")}
    data.update(dtype="uint8",bytes_per_event=5,future_targets_verified=True)
    Path(__file__).with_name("packed-"+name+"-check.json").write_text(json.dumps(data,indent=2)+"\n")


class BatchColumns:
    def __init__(self,tokens,packed,device,n_opens):
        self.items,self.et,self.es=tokens
        self.packed=packed
        self.device=device
        self.n_opens=n_opens
        self.index=None
        self.batch={}

    def column(self,key):
        return BatchColumn(self,key)

    def get(self,index):
        if self.index is not index:
            pos=index.to("cpu").numpy()
            delta=self.packed[pos]
            destination=pos[...,None]+delta
            targets=np.where(delta!=0,self.items[destination],np.int32(-1))
            fields=dict(item=self.items[pos],et=self.et[pos],es=self.es[pos],new=targets[...,0],
                        opens=targets[...,1:1+self.n_opens],fe=targets[...,1])
            self.batch={k:torch.from_numpy(np.ascontiguousarray(v)).to(self.device,non_blocking=True) for k,v in fields.items()}
            self.index=index
        return self.batch


class BatchColumn:
    def __init__(self,owner,key):
        self.owner,self.key=owner,key

    def __getitem__(self,index):
        return self.owner.get(index)[self.key]


def check_gathers(off,tokens,packed,new,fe,opens):
    rng=np.random.default_rng(87117)
    loader=BatchColumns(tokens,packed,torch.device("cpu"),4)
    total=0
    for _ in range(4):
        seq=rng.integers(len(off)-1,size=128)
        lengths=off[seq+1]-off[seq]
        ar=np.arange(lengths.max())
        idx=np.where(ar[None,:]<lengths[:,None],off[seq,None]+ar[None,:],0)
        indices=torch.from_numpy(idx)
        for key,source in zip(("item","et","es","new","fe","opens"),(*tokens,new,fe,opens),strict=True):
            np.testing.assert_array_equal(loader.column(key)[indices].numpy(),source[idx])
        total+=indices.numel()
    return total


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",choices=("all","no_test","window1","window2","window3"))
    build(p.parse_args().corpus)
