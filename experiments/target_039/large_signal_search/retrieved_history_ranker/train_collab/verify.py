"""Recompute selected train rows from all raw histories without using the exporter's donor-window index."""
import argparse
from collections import defaultdict
import json
import time

import numpy as np
import polars as pl

from . import export
from .source import HERE,META,arr,atomic_json,day,global_source


def raw_rosters(days,paths):
    # Recompute each historical selection directly from the raw native metadata with a strict time filter.
    owner=np.concatenate([arr('train',p,'uid') for p in sorted(paths)])
    timestamp=np.concatenate([arr('train',p,'timestamp') for p in sorted(paths)])
    feeds=np.concatenate([arr('train',p,'feed') for p in sorted(paths)])
    out={};roster_counts={}
    for d in [*sorted(days),None]:
        permitted=owner>0
        if d is not None:permitted &= timestamp<(d*86400-10800)
        o,t,f=owner[permitted],timestamp[permitted],feeds[permitted]
        ranking=np.lexsort((f,t,o));o=o[ranking];last=np.r_[o[1:]!=o[:-1],True] if len(o) else np.zeros(0,bool)
        result=np.full(owner.max()+1,-1,'i4')
        result[o[last]]=f[ranking[last]];out[d]=result;roster_counts[str(d)]=int(last.sum())
    return out,roster_counts


def examples(parts,paths):
    packed=[]; look=[]
    for p in parts:
        x=export.read_part(p);u,t,off,i=(arr('train',p,k) for k in ('uid','timestamp','offset','iid'))
        hf,h=export.reader(paths,'train',p);d=day(t);counts=np.bincount(d-d.min());valid=np.flatnonzero(counts>=50)+d.min()
        dates=np.unique(valid[[0,len(valid)//2,-1]])
        look.append((p,x,u,t,off,i,hf,h,d,dates))
    days=set(int(d) for row in look for d in row[-1]);roster,roster_counts=raw_rosters(days,paths)
    for p,x,u,t,off,i,hf,h,ds,days_ in look:
        owner_lists=defaultdict(list)
        for f in np.flatnonzero(np.isin(ds,days_)):
            if u[f]>0 and roster[int(ds[f])][u[f]]>=0:
                owner_lists[int(roster[int(ds[f])][u[f]])].append(f)
        # Deterministically enrich for own exposures without using the real ranking labels.
        self_rows=set()
        for k in sorted(paths):
            raw_f=arr('train',k,'feed');indices=np.flatnonzero(np.isin(raw_f,list(owner_lists)))
            if not len(indices):continue
            doc=pl.read_parquet(paths[k],columns=['feed_id','history__item_id'],low_memory=True,parallel='none')
            for j in indices:
                seq=doc['history__item_id'][int(j)]
                if seq is None or len(seq)==0:continue
                seq=seq.to_numpy();sf=int(raw_f[j])
                for f in owner_lists[sf]:
                    matched=np.flatnonzero(np.isin(i[off[f]:off[f+1]],seq))
                    if len(matched):self_rows.add(int(off[f]+matched[0]))
            if len(self_rows)>=4:break
        rng=np.random.default_rng(7345+p);rd=np.repeat(ds,np.diff(off));rows=set(sorted(self_rows)[:4])
        for d in days_:
            ids=np.flatnonzero(rd==d);rows.update(rng.choice(ids,5,replace=False).tolist())
            rows.update(ids[np.argsort(x[ids,3],kind='stable')[-3:]].tolist())
            if np.any(x[ids,0]>0):
                near=ids[x[ids,0]>0];rows.update(rng.choice(near,min(5,len(near)),replace=False).tolist())
        for r in sorted(rows):
            f=int(np.searchsorted(off[1:],r,'right'));weights={}
            for j,a in enumerate(h[hf[f]:hf[f+1]].tolist()):
                if a>0:weights.setdefault(a,j)
            packed.append((p,r,int(i[r]),int(u[f]),int(ds[f]),weights,x[r]))
    return packed,roster,roster_counts


def direct(parts):
    begin=time.monotonic();paths=global_source.inventory('train')
    ex,rosters,roster_counts=examples(parts,paths)
    byid=defaultdict(list)
    for j,row in enumerate(ex):byid[row[2]].append(j)
    mask=(1<<20)-1;pre=np.zeros(mask+1,bool);pre[np.array(list(byid))&mask]=True
    sums=np.zeros((len(ex),5),'i8');occ=[[] for _ in ex]
    expired=future=anon=removed=fallback=0;future_day_examples={}
    for p,path in sorted(paths.items()):
        u,t,f=(arr('train',p,k) for k in ('uid','timestamp','feed'))
        frame=pl.read_parquet(path,columns=['feed_id','history__item_id','history__event_type'],parallel='none',low_memory=True)
        np.testing.assert_array_equal(frame['feed_id'].to_numpy(),f)
        idscol=frame['history__item_id'];etcol=frame['history__event_type'];n=idscol.list.len().fill_null(0).to_numpy()
        use=pl.Series(n>0);ids=idscol.filter(use).explode().to_numpy();types=etcol.filter(use).explode().to_numpy()
        off=np.r_[0,np.cumsum(n,dtype='i8')]
        potential=np.flatnonzero(pre[ids&mask]);sig=np.fromiter((int(ids[j]) in byid for j in potential),bool,len(potential))
        matches=potential[sig];owners=np.searchsorted(off[1:],matches,'right')
        for row,doc in zip(matches.tolist(),owners.tolist()):
            c=int(ids[row]);kind=int(types[row]);uid=int(u[doc]);stamp=int(t[doc]);feed=int(f[doc]);where=int(row-off[doc])
            for j in byid[c]:
                _,_,_,buyer,d,weights,_=ex[j]
                if uid==0:anon+=1;continue
                if stamp>=d*86400-10800:
                    future+=1
                    if int(day(stamp))==d:future_day_examples[str(d)]=1+future_day_examples.get(str(d),0)
                    continue
                if rosters[d][uid]!=feed:expired+=1;continue
                if uid==buyer:removed+=1;continue
                fallback+=int(feed!=rosters[None][uid]);sums[j,0]+=1
                if 1<=kind<=4:sums[j,kind]+=1
                if not weights:continue
                l,r=max(int(off[doc]),row-20),min(int(off[doc+1]),row+21);s=0.
                for distance,item in enumerate(ids[l:r].tolist(),l-row):
                    if item!=c and item in weights:s+=(.95**weights[item])/abs(distance)
                occ[j].append((stamp,feed,where,s))
        if (p+1)%128==0:print('direct raw',p+1,round(time.monotonic()-begin,1),flush=True)
    total_error=0.;over=0;nonzero=0
    for j,records in enumerate(occ):
        over+=len(records)>3000
        if len(records)>3000:records=sorted(records,key=lambda z:(-z[0],-z[1],z[2]))[:3000]
        wt=sum(v[3] for v in records);cnt=len(records)
        expected=np.array([wt,cnt,wt/np.sqrt(1+cnt),*sums[j]],'f4')
        actual=ex[j][-1];total_error=max(total_error,float(np.abs(expected-actual).max()))
        np.testing.assert_array_equal(actual,expected);nonzero+=int(actual[0]>0)
    if removed==0 or fallback==0 or not expired or not future or anon==0:raise ValueError('Incomplete real temporal challenges')
    oldest=min(d for d in rosters if d is not None)
    assert roster_counts[str(oldest)]==0 and all(not row[-1].any() for row in ex if row[4]==oldest)
    return dict(real_shards=parts,selected_raw_rows=len(ex),source_shards=512,source_days=roster_counts,
                max_absolute_float32_error=total_error,nonzero_sequence_rows=nonzero,real_rows_over_cap=int(over),
                previous_snapshot_used=fallback,own_occurrences_removed=removed,anonymous_occurrences_excluded=anon,
                future_occurrences_excluded=future,nonlatest_prior_occurrences_excluded=expired,
                same_day_excluded=future_day_examples,seconds=time.monotonic()-begin)


def synthetic():
    # 3006 earlier distinct owners, two invalid same-owner/future snapshots, and one previous snapshot alias.
    n=3006
    meta=np.empty((n+2,8),'i4');meta[:n,0]=np.arange(n)+1;meta[:n,1]=86400+np.arange(n);meta[:n,2]=10000+np.arange(n)
    meta[:n,3]=np.arange(n)*2;meta[:n,4]=2;meta[:n,5]=0;meta[:n,6]=2;meta[:n,7]=99
    meta[n]=[n+1,86393,60000,0,2,1,2,3]
    meta[n+1]=[n+1,4*86400,60001,2,2,1,5,99]
    ids=np.tile([41,61],n).astype('i4');types=np.tile([2,1],n).astype('u1')
    # Recipient's own snapshot and all future snapshots are excluded before the 3,000 cap.
    ids[2*6+1]=51
    older=np.array([41,51,41,71],'i4');et=np.array([4,1,3,1],'u1')
    api,_=export.bind();keys=np.array([41],'i4')
    idx=api.prepare(keys,1,meta,len(meta),ids,types,older,et,3,3)
    try:
        actual=np.zeros((1,8),'f4');audit=np.zeros(4,'i8');off=np.array([0,1],'i4')
        code=api.query(idx,1,np.array([n],'i4'),np.array([3],'i4'),np.array([3*86400],'i4'),off,
                       keys,off,np.array([51],'i4'),actual,audit)
        assert not code
        # 3,005 regular events plus one valid fallback; the oldest six, including the fallback,
        # are outside the 3,000 sequence cap, yet all still contribute to unrestricted counts.
        target=np.array([1,3000,1/np.sqrt(3001),3006,0,3005,0,1],'f4')
        np.testing.assert_array_equal(actual[0],target)
        assert audit.tolist()==[1,1,1,1]
    finally:api.close_index(idx)
    return dict(fields=actual[0].tolist(),audit=audit.tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--parts',type=int,nargs='+',default=export.PILOT)
    args=parser.parse_args()
    result=dict(synthetic=synthetic(),replay=direct(args.parts))
    atomic_json(HERE/'verified.json',result);print(json.dumps(result),flush=True)
