"""Compact splittable embedding tables and construct matched historical next-item tasks."""
import argparse
import json
import numpy as np
from .data import WORK, HERE, BOOK, VEC_ROOT, SUP, embeddings, WIDTH

def gather(raw, mapping):
    return np.where(raw >= 0, mapping[raw.clip(0)], 0).astype("i4")


def pack(split):
    bank = embeddings(VEC_ROOT[split])
    parts = ["organic","source"] if split=="train" else [split]
    used = np.zeros(len(bank), bool)
    for p in parts:
        hist = np.load(WORK/f"{p}-idx.npy", mmap_mode="r")
        used[hist[hist>=0]] = True
        if p!="organic":
            ci = np.load(SUP/p/"cand_idx.npy", mmap_mode="r")
            used[ci[ci>=0]] = True
    selected = np.flatnonzero(used)
    remap = np.zeros(len(bank),"i4")
    remap[selected] = np.arange(1,len(selected)+1)
    vec = np.lib.format.open_memmap(WORK/f"{split}-vectors.npy",mode="w+",dtype="i1",shape=(len(selected)+1,128))
    vec[0] = 0
    for j in range(0,len(selected),65536):
        ix=selected[j:j+65536]
        vec[j+1:j+1+len(ix)] = bank[ix]
    vec.flush()
    book = np.load(BOOK[split],mmap_mode="r")
    np.save(WORK/f"{split}-codes.npy",np.r_[0,book[selected].astype("i4")+1].astype("i2"))
    for p in parts:
        np.save(WORK/f"{p}-history.npy",gather(np.load(WORK/f"{p}-idx.npy",mmap_mode="r"),remap))
        if p!="organic":
            np.save(WORK/f"{p}-candidate.npy",gather(np.load(SUP/p/"cand_idx.npy"),remap))
    if split=="train":
        ids=np.load("/tmp/avito-item-pair-towers/idx-to-id.npy",mmap_mode="r")
        stable=np.r_[0,ids[selected]].astype("i4")
        np.save(WORK/"train-items.npy",stable)
    print("compact vectors",split,len(selected),flush=True)


def rival(tokens, keys, owners, rng):
    # A cyclic shift inside each stratum fixes all target marginals.
    order = np.lexsort((rng.random(len(owners)), keys))
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    sizes = np.diff(np.r_[starts,len(keys)])
    jumps = rng.integers(1,np.maximum(2,sizes))
    rel = np.arange(len(order))-np.repeat(starts,sizes)
    at = np.repeat(starts,sizes)+(rel+np.repeat(jumps,sizes))%np.repeat(sizes,sizes)
    dest = np.empty(len(owners),"i4")
    dest[order] = order[at]
    assert np.array_equal(keys[dest], keys)
    return np.where(owners[dest]!=owners,tokens[dest],0)


def tasks():
    x = np.load(WORK/"organic-history.npy",mmap_mode="r")
    codes=np.load(WORK/"train-codes.npy")
    ids=np.load(WORK/"train-items.npy",mmap_mode="r")
    cat=np.load(WORK/"organic-cat.npy",mmap_mode="r")
    source=np.load(WORK/"organic-source.npy",mmap_mode="r")
    counts=(x>0).sum(1)
    fit=np.load(WORK/"organic-fit.npy")
    rng=np.random.default_rng(45128)
    report={}
    for name,use in [("train",fit),("hold",~fit)]:
        buyers=np.flatnonzero(use&(counts>=6))
        cuts = np.broadcast_to(np.arange(16), (len(buyers),16))
        maxpos=np.minimum(16,counts[buyers]-4)
        noise=rng.random(cuts.shape)
        noise[cuts>=maxpos[:,None]]=2
        ix=np.argsort(noise,axis=1)[:,:4]
        owner=np.repeat(buyers,4);where=ix.flatten()
        eligible=where<np.repeat(maxpos,4)
        owner=owner[eligible];where=where[eligible]
        target=x[owner,where];code=codes[target].astype("i4")
        c=cat[owner,where].astype("i4")
        recent_history=x[owner]
        older=np.arange(WIDTH)[None,:]>where[:,None]
        item=ids[target]
        novel=(item>0)&~((ids[recent_history]==item[:,None])&older).any(1)&(code>0)&(c>0)
        owner,where,target,code,c,item=(v[novel] for v in (owner,where,target,code,c,item))
        # The two difficult distractors must agree on the observed destination source as well.
        origin=source[owner,where].astype("i4")
        fine=(c*4097+code)*32+origin
        coarse=(c*64+(code-1)//64)*32+origin
        negatives=[rival(target,keys,owner,rng) for keys in (fine,coarse,np.zeros(len(owner),"i4"))]
        for j,n in enumerate(negatives):
            prev=ids[x[owner]]
            valid=(ids[n]>0)&(ids[n]!=item)&~((prev==ids[n,None])&(np.arange(WIDTH)>where[:,None])).any(1)
            negatives[j]=np.where(valid,n,0)
        keep=np.logical_or.reduce([v>0 for v in negatives])
        task=np.column_stack((owner,where,target,*negatives))[keep].astype("i4")
        rng.shuffle(task)
        np.save(WORK/f"{name}-tasks.npy",task)
        report[name]=dict(tasks=len(task),buyers=int(np.unique(task[:,0]).size),
                          rivals=(task[:,3:]>0).sum(0).tolist(),
                          positive_codes=int(np.unique(codes[task[:,2]]).size))
        print(name,report[name],flush=True)
    (HERE/"historical-pairs.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=["train","val","tasks"])
    arg=parser.parse_args()
    if arg.part=="tasks": tasks()
    else: pack(arg.part)
