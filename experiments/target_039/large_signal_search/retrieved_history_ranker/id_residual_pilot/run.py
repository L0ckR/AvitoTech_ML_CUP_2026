"""Train an exact-listing next-feed-open residual from strictly earlier train histories on CPU."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import polars as pl

from ..population.build import arr,atomic_json
from ..seq_covisits.full import source
from ..event_counts import source as typed

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/id-residual-pilot')
RQ=Path('/tmp/avito-revisit-duels')
NCAT=64
WEIGHTS=np.array([8,4,2,1])
STATS=('train_buyers','historical_events','feed_opens','first_feed_opens','with_earlier_semantic_context','relevant_training_targets')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def kernel():
    path=WORK/('accumulate-'+digest(HERE/'fit.cpp')[:16]+'.so')
    if not path.exists():
        temp=path.with_suffix('.tmp.so')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'fit.cpp'),'-o',str(temp)],check=True)
        temp.replace(path)
    func=ctypes.CDLL(str(path)).accumulate
    ptr=np.ctypeslib.ndpointer
    def a(t):
        return ptr(dtype=t, flags='C_CONTIGUOUS')
    integer=ctypes.c_int
    func.argtypes=[integer,a('i4'),a('i4'),a('u1'),a('i4'),a('i4'),a('i1'),a('i1'),a('i2'),integer,
                   a('i4'),integer,a('i4'),a('i4'),a('i8'),a('i8'),integer,a('i8')]
    func.restype=integer
    return func


def book(split):
    raw=np.load(RQ/f'rq-{split}.npy',mmap_mode='r')
    if raw[-1]!=-1 or raw[:-1].min()<0 or raw[:-1].max()>=4096:
        raise ValueError('Unexpected RQ table or terminal padding code')
    return raw[:-1]


def groups(cat,idx,codes):
    sid=np.full(len(idx),64,'i4')
    ok=idx>=0
    sid[ok]=codes[idx[ok]].astype('i4')//64
    if sid.min()<0 or sid.max()>64 or cat.min()<0 or cat.max()>=NCAT:
        raise ValueError('Bad catalog coordinates')
    return cat.astype('i4')*65+sid


def candidate_dictionary():
    codes=book('val')
    ids=np.concatenate([arr('val',k,'iid') for k in range(64)])
    g=np.concatenate([groups(arr('val',k,'cat'),arr('val',k,'idx'),codes) for k in range(64)])
    items,pos=np.unique(ids,return_index=True)
    mapping=np.full(int(items[-1])+1,-1,'i4')
    mapping[items]=np.arange(len(items),dtype='i4')
    grouped=g[pos]
    ambiguous=np.unique(mapping[ids[grouped[mapping[ids]]!=g]])
    grouped[ambiguous]=-1
    return items,mapping,grouped


def query_codes(hid,hidx,length,codes):
    found=set()
    context=[]
    for i in range(min(16,length)):
        key=int(hid[i])
        if key>0 and hidx[i]>=0 and key not in found:
            context.append(int(codes[hidx[i]])//64)
            found.add(key)
            if len(context)==4:break
    return context


def verify_sample(md,local,lookups,source_items,types,codes,qmap,fn):
    """Independent brute force, including first occurrence across the entire prior history."""
    hidx,hcat,hsrc=lookups
    actual=np.flatnonzero(local>=0)[:32]
    compact=md[actual].copy()
    local=local[actual]
    items=np.unique(np.concatenate([source_items[o:o+n] for o,n in compact[:,3:]]))
    kept=items[(items>=0)&(items<len(qmap))]
    kept=kept[qmap[kept]>=0]
    tiny_map=qmap.copy()
    tiny_map[kept]=np.arange(len(kept),dtype='i4')
    counts=np.zeros((len(kept),64),'i4'); n=np.zeros(len(kept),'i4')
    bg=np.zeros((NCAT*65,64),'i8');hist=np.zeros(64,'i8');stats=np.zeros(len(STATS),'i8')
    if fn(len(compact),compact,source_items,types,local,hidx,hcat,hsrc,codes,len(codes),tiny_map,len(tiny_map),
          counts,n,bg,hist,NCAT,stats):raise ValueError('Tiny native reference')
    slow=np.zeros_like(counts);nb=np.zeros_like(n);prior=np.zeros_like(bg)
    dictionary={int(id):j for j,id in enumerate(kept)}
    for record,row in zip(compact,local,strict=True):
        offset,length=record[3:]
        h=source_items[offset:offset+length]
        for i in range(min(length,128)):
            id=int(h[i])
            if (id<=0 or types[offset+i]!=1 or hsrc[row,i]!=1 or np.any(h[i+1:]==id)):continue
            anchors=query_codes(h[i+1:128],hidx[row,i+1:128],min(length,128)-i-1,codes)
            if not anchors:continue
            g=int(hcat[row,i])*65+(int(codes[hidx[row,i]])//64 if hidx[row,i]>=0 else 64)
            np.add.at(prior[g],anchors,WEIGHTS[:len(anchors)])
            if id in dictionary:
                j=dictionary[id]
                np.add.at(slow[j],anchors,WEIGHTS[:len(anchors)])
                nb[j]+=1
    for a,b in ((counts,slow),(n,nb),(bg,prior),(hist,prior.sum(axis=0))):np.testing.assert_array_equal(a,b)
    return dict(donors=len(compact),events=int(np.sum(compact[:,4])),fresh_opens_with_context=int(stats[4]))


def fit(mapping):
    manifest=read(source.CARD); type_manifest=read(typed.CARD)
    if type_manifest['items_archive_sha256']!=manifest['sha256_of_per_shard_digests']:raise ValueError('History mismatch')
    source_items=np.memmap(source.ITEMS,'i4','r')
    types=np.memmap(typed.TYPES,'u1','r')
    md=np.memmap(source.META,'i4','r').reshape(-1,5)
    if len(source_items)!=len(types) or len(source_items)!=manifest['source_events']:raise ValueError('Bad event archive')
    excluded=np.unique(np.concatenate([arr(s,k,'uid') for s in ('val','test') for k in range(64)]))
    usable=(md[:,0]>0)&~np.isin(md[:,0],excluded)
    first=min(int(arr(s,k,'timestamp').min()) for s in ('val','test') for k in range(64))
    if md[:,1].max()>=first or len(np.unique(md[:,0]))!=len(md):raise ValueError('Donor overlap in time or identity')
    spans=np.r_[0,np.cumsum([r[0] for r in manifest['records']])]
    K=int(mapping.max())+1
    out=np.zeros((K,64),'i4');n=np.zeros(K,'i4')
    bg=np.zeros((NCAT*65,64),'i8'); hist=np.zeros(64,'i8');stats=np.zeros(len(STATS),'i8')
    codes=book('train'); fn=kernel(); start=time.monotonic()
    for k,(lo,hi) in enumerate(zip(spans[:-1],spans[1:],strict=True)):
        block=md[lo:hi]
        feeds=arr('train',k,'feed'); order=np.argsort(feeds)
        local=order[np.searchsorted(feeds[order],block[:,2])].astype('i4')
        np.testing.assert_array_equal(feeds[local],block[:,2])
        np.testing.assert_array_equal(arr('train',k,'uid')[local],block[:,0])
        local[~usable[lo:hi]]=-1
        lookups=tuple(arr('train',k,s) for s in ('hidx','hcat','hsource'))
        if k==0:
            verified=verify_sample(block,local,lookups,source_items,types,codes,mapping,fn)
        rc=fn(len(block),block,source_items,types,local,*lookups,codes,len(codes),mapping,len(mapping),
              out,n,bg,hist,NCAT,stats)
        if rc: raise ValueError(f'Unexpected source coordinate in shard {k}: {rc}')
        if (k+1)%32==0:
            progress=dict(parts=k+1,seconds=time.monotonic()-start,**dict(zip(STATS,stats.tolist())))
            atomic_json(WORK/'progress.json',progress)
            print(progress,flush=True)
    if stats[0]!=usable.sum() or n.sum()!=stats[-1] or not np.array_equal(hist,bg.sum(axis=0)):raise ValueError('Totals mismatch')
    report=dict(sha_source_manifest=digest(source.CARD),sha_typed_manifest=digest(typed.CARD),train_parts=len(spans)-1,
                train_last=int(md[:,1].max()),official_first=first,excluded_known_donors=int((~usable).sum()),
                brute_force=verified,seconds=time.monotonic()-start,**dict(zip(STATS,stats.tolist())))
    return out,n,bg,hist,report


def shuffled(n,category):
    active=np.flatnonzero((n>=2)&(category>=0))
    strata=category[active]*32+np.floor(np.log2(n[active])).astype('i4')
    rng=np.random.default_rng(20261121)
    order=np.lexsort((rng.random(len(active)),strata))
    ids=active[order]; groups=strata[order]
    breaks=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(ids)]
    perm=np.arange(len(n),dtype='i4'); supported=np.zeros(len(n),bool)
    for lo,hi in zip(breaks[:-1],breaks[1:],strict=True):
        if hi-lo<=1:continue
        vals=ids[lo:hi];perm[vals]=np.roll(vals,1);supported[vals]=True
    if np.any(perm[supported]==np.flatnonzero(supported)) or not np.array_equal(np.sort(perm),np.arange(len(n))):
        raise ValueError('ID derangement failed')
    return perm,supported


def predict(mapping,category,counts,n,bg,hist):
    perm,active=shuffled(n,category); mass=counts.sum(axis=1,dtype='i4')
    common=(hist+.5)/(hist.sum()+32)
    prior=(bg+15*common[None,:])/(bg.sum(axis=1)[:,None]+15)
    code=book('val'); parts=[]
    for k in range(64):
        feed,sz,hid,hidx,hlen,iid=(arr('val',k,s) for s in ('feed','size','hid','hidx','hlen','iid'))
        off=np.r_[0,np.cumsum(sz)]; ix=mapping[iid]
        valid=active[ix].copy(); arms=np.zeros((2,len(iid)),'f4')
        for row,(lo,hi) in enumerate(zip(off[:-1],off[1:],strict=True)):
            anchors=query_codes(hid[row],hidx[row],hlen[row],code)
            if not anchors:
                valid[lo:hi]=False
                continue
            slots=np.flatnonzero(valid[lo:hi])+lo; q=ix[slots]
            baseline=prior[category[q,None],anchors]
            w=WEIGHTS[:len(anchors)]
            for arm,ids in enumerate((q,perm[q])):
                prob=(counts[ids[:,None],anchors]+180*baseline)/(mass[ids,None]+180)
                arms[arm,slots]=np.log(prob/baseline).clip(-3,3)@w/w.sum()
        parts.append(pl.DataFrame(dict(feed_id=np.repeat(feed,sz),item_id=iid,real=arms[0],sham=arms[1],supported=valid)))
    val=pl.concat(parts).sort('feed_id','item_id')
    if len(val)!=1_389_971 or val.select('feed_id','item_id').is_duplicated().any():raise ValueError('Invalid official keys')
    return val,dict(trained_ids=int((n>0).sum()),support_two=int((n>=2).sum()),shufflable_ids=int(active.sum()),
                    ambiguous_target_strata=int((category<0).sum()),queried_ids=len(n))


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items,mapping,category=candidate_dictionary()
        out,n,bg,hist,report=fit(mapping)
        val,coverage=predict(mapping,category,out,n,bg,hist)
        temp=WORK/'candidate.tmp.parquet'; val.write_parquet(temp); os.replace(temp,WORK/'val.parquet')
        atomic_json(HERE/'fit.json',dict(**report,**coverage,sha_prediction=digest(WORK/'val.parquet'),
                    sha_train_codes=digest(RQ/'rq-train.npy'),sha_val_codes=digest(RQ/'rq-val.npy'),
                    protocol_sha=digest(HERE/'protocol.md'),candidate_rows=len(val),supported_rows=int(val['supported'].sum())))


if __name__=='__main__':main()
