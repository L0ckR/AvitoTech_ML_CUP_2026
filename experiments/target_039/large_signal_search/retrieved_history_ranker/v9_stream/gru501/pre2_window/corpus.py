"""Reconstruct the first pre2 window roster across all source shards; export real local sequence examples."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from ....population.build import arr, atomic_json
from ....history import CACHE,load_shard

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-pre2-window1-cpu')
START=int(datetime.fromisoformat('2026-09-09T00:00:00+03:00').timestamp())
END=int(datetime.fromisoformat('2026-09-12T00:00:00+03:00').timestamp())


def select(uid,ts,feed,h,interval,last):
    indices=np.flatnonzero(interval)
    known=indices[uid[indices]!=0]
    ordered=known[np.lexsort((feed[known],ts[known],uid[known]))]
    if last:
        selected=ordered[np.r_[uid[ordered[1:]]!=uid[ordered[:-1]],True]]
    else:
        selected=ordered[np.r_[True,uid[ordered[1:]]!=uid[ordered[:-1]]]]
    anonymous=indices[uid[indices]==0]
    result=np.sort(np.r_[selected,anonymous])
    assert len(np.unique(uid[selected]))==len(selected)
    return result[h[result]>0]


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    values={k:[] for k in ['uid','timestamp','feed','length']}
    limits=[0]
    for k in range(512):
        p=CACHE/'train'/f'{k:03d}.npz'
        with np.load(p) as cache:
            length=cache['length']
        for f in ('uid','timestamp','feed'):
            values[f].append(arr('train',k,f).copy())
        assert len(length)==len(values['uid'][-1])
        values['length'].append(length);limits.append(limits[-1]+len(length))
    uid,ts,feed,h=(np.concatenate(values[k]) for k in ('uid','timestamp','feed','length'))
    w=(ts>=START)&(ts<END)
    bg=select(uid,ts,feed,h,ts<START,True);win=select(uid,ts,feed,h,w,False)
    sums=[int(h[a].sum()) for a in (bg,win)]
    if (w.sum(),len(bg),len(win),sum(sums))!=(816624,796342,750809,285040064):
        raise ValueError(('Roster drift from independent source',w.sum(),len(bg),len(win),sums))
    np.savez_compressed(WORK/'roster.npz',limits=np.asarray(limits,'i4'),background=bg.astype('i4'),window=win.astype('i4'))
    # Twelve true sequences from each role, selected without reading clicks and spread across buyers.
    # Constrain to the first four shards to bound raw parquet I/O; the roster above covers all 512.
    rng=np.random.default_rng(501)
    samples=[]
    for g in (bg,win):
        pool=g[(g<limits[4])&(h[g]>=48)&(uid[g]>0)]
        samples.append(np.sort(rng.choice(pool,12,replace=False)))
    selected=np.r_[*samples]
    ids=[];idx=[];cats=[];types=[];sources=[]
    parts=np.searchsorted(limits,selected,side='right')-1
    shards={k:load_shard('train',int(k)) for k in np.unique(parts)}
    for row,k in zip(selected,parts):
        j=row-limits[k];sh=shards[k];n=int(h[row])
        assert sh.feed[j]==feed[row] and sh.hlen[j]==n
        for dst,col in zip((ids,idx,cats,types,sources),('hid','hidx','hcat','htype','hsource')):
            dst.append(np.array(getattr(sh,col)[j,:n][::-1]))
    out=WORK/'sample.npz'
    np.savez_compressed(out,item=np.concatenate(ids),index=np.concatenate(idx),category=np.concatenate(cats),
                        event=np.concatenate(types),source=np.concatenate(sources),off=np.r_[0,h[selected].cumsum()],
                        feed=feed[selected],uid=uid[selected],timestamp=ts[selected],roles=np.repeat([0,1],12))
    proof=dict(shards=512,start=START,end=END,background_sequences=len(bg),window_sequences=len(win),
               background_tokens=sums[0],window_tokens=sums[1],tokens=sum(sums),window_feeds=int(w.sum()),
               background_latest=int(ts[bg].max()),window_earliest=int(ts[win].min()),window_latest=int(ts[win].max()),
               matching_original_counts=True,sample_feeds=24,sample_events=len(np.concatenate(ids)),
               sample_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),roster_sha256=hashlib.sha256((WORK/'roster.npz').read_bytes()).hexdigest(),
               random_seed=501)
    atomic_json(HERE/'corpus.json',proof)
    print(proof,flush=True)


if __name__=='__main__':
    main()
