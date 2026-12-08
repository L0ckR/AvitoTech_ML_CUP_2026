"""Verify both direction conventions against independent chronological loops on original donor histories."""
import ctypes as ct
import json
import subprocess

import numpy as np
import polars as pl

from .data import HERE,WORK,FILES,KEY,HIST,CAT,KIND,SOURCE,INTEGER,LONG


def shuffle(rows,feed):
    state=(feed*0x9e3779b9+0x85ebca6b)&0xffffffff or 1
    copied=list(rows); groups={}
    for index,(raw,category,_,source) in enumerate(rows):
        if raw>0: groups.setdefault((category,source),[]).append(index)
    for _,ix in sorted(groups.items()):
        for length in reversed(range(2,len(ix)+1)):
            state^=(state<<13)&0xffffffff
            state^=state>>17
            state^=(state<<5)&0xffffffff
            a,b=ix[length-1],ix[state%length]
            copied[a],copied[b]=copied[b],copied[a]
    return copied


def brute(rows,terms,histories,action,semantic=False):
    events=[(pos,raw,cat,kind) for pos,(raw,cat,kind,source) in enumerate(rows) if raw>0]
    grouped={}
    for pos,item,cat,kind in events:grouped.setdefault(item,[]).append((pos,cat,kind))
    met=set();preferences=set()
    for a,item,cat,kind in events:
        # Every edge's left endpoint is the more recent event.
        for b,other,group,old_type in events:
            if item==other or cat!=group or not 0<b-a<=12:continue
            met.add((item,other));met.add((other,item))
            if action and kind>1 and old_type==1:
                preferences.add((item,other))
    if not action:
        for target,positions in grouped.items():
            for (a,cat,_),(b,_,_) in zip(positions,positions[1:]):
                for c,other,group,_ in events:
                    if other!=target and cat==group and a<c<b and c-a<=12 and b-c<=12:
                        preferences.add((target,other))
    marg=[];query=[]
    for raw,hist in zip(terms,histories):
        obs=grouped.get(raw,[])
        won={x for a,x in preferences if a==raw}
        lost={a for a,x in preferences if x==raw}
        rivals={b for a,b in met if a==raw}
        marg.append([bool(obs),any(k>1 for _,_,k in obs) if action else len(obs)>1,bool(rivals),bool(won),bool(lost)])
        if semantic:
            rivals,won,lost=({(v*5)%13 for v in coll} for coll in (rivals,won,lost))
        query.append([bool(rivals&hist),bool(won&hist),bool(lost&hist)])
    return np.asarray(marg),np.asarray(query)


def main():
    rng=np.random.default_rng(490238)
    ff=[]
    for p in rng.choice(FILES,size=8,replace=False):
        frame=pl.read_parquet(p,columns=[KEY,HIST,CAT,KIND,SOURCE]).sample(n=24,seed=512)
        ff.extend(frame.iter_rows(named=True))
    binary=WORK/'audit.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'collect.cpp'),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary)).collect
    lib.argtypes=[ct.c_int]*5+[INTEGER]*12+[LONG]+[INTEGER]*3;lib.restype=None
    totals=np.zeros((3,2,8),'i8');profiles=0;events=0
    for rr in ff:
        cols=[np.array(rr[c] or [],dtype='i4') for c in (HIST,CAT,KIND,SOURCE)]
        ids,cat,kind,source=cols
        if not len(ids) or not (ids>0).any():continue
        # A local bijection avoids allocating a 112-million-ID lookup for every small audit.
        terms=np.unique(ids[ids>0])
        local=np.where(ids>0,np.searchsorted(terms,ids)+1,-1).astype('i4')
        count=len(terms);indices=np.arange(count,dtype='i4')
        lookup=np.r_[-1,indices].astype('i4')
        row=indices.copy();co=np.arange(count+1,dtype='i4')
        hs=[set((indices[(indices%3)!=c]+1).tolist()) for c in (0,1,2)]
        rowfeed=indices%3
        for action in (0,1,2):
            mask=((kind==1)|((kind>=2)&(kind<=9)&(source==1))) if action else (kind==1)&(source==1)
            rows=list(zip(np.where(mask,local,-1).tolist(),cat.tolist(),kind.tolist(),source.tolist()))
            im=np.zeros((2,2,count,5),'i4');qm=np.zeros((2,2,count,3),'i4')
            tags=(local*5)%13
            anchors=[{(v*5)%13 for v in h} for h in hs] if action==2 else hs
            history=np.concatenate([np.array(sorted(h),dtype='i4')-(0 if action==2 else 1) for h in anchors])
            offsets=np.r_[0,np.cumsum([len(v) for v in anchors])].astype('i8')
            lib(action,1,len(lookup),count,count,lookup,np.array([0,len(ids)],'i4'),local,cat,kind,source,tags,
                np.array([rr[KEY]],'i4'),np.array([3],'i4'),co,row,rowfeed,offsets,history,im,qm)
            for arm,ordered in enumerate((rows,shuffle(rows,rr[KEY]))):
                ci,cq=brute(ordered,indices+1,[anchors[r] for r in rowfeed],action,action==2)
                for pp in range(2):
                    np.testing.assert_array_equal(im[pp,arm],ci)
                    np.testing.assert_array_equal(qm[pp,arm],cq)
                totals[action,arm]+=np.r_[ci.sum(0),cq.sum(0)]
        profiles+=1;events+=len(ids)
    assert np.min(totals[:,:,3:5])>0
    record=dict(profiles=profiles,raw_events=events,aggregate_checked_counts=totals.tolist())
    (HERE/'audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)

if __name__=='__main__':
    main()
