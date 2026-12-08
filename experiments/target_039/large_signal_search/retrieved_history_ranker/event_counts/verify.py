"""Directly verify real source types, owner exclusions, untruncated counts and both official outputs."""
import hashlib
import json
import time

import numpy as np
import polars as pl

from .build import HERE,WORK,TERM,GLOBAL,TABLE,TYPES,arr,atomic_json,history


def check_source(meta,items,types,catalog):
    starts=np.r_[0,np.cumsum([r[0] for r in catalog['records']],dtype='i8')]
    train=history.inventory('train');size=0
    for k in sorted(np.random.default_rng(97546).choice(512,8,replace=False)):
        frame=pl.read_parquet(train[k],columns=['feed_id','history__item_id','history__event_type'],
                              low_memory=True,parallel='none')
        f=frame['feed_id'].to_numpy(); sub=meta[starts[k]:starts[k+1]]
        sel=frame.filter(pl.col('feed_id').is_in(pl.Series(sub[:,2].copy()).implode()))
        np.testing.assert_array_equal(sel['feed_id'].to_numpy(),sub[:,2])
        if len(sel)>len(f):raise ValueError('Source row repeated')
        one=sel['history__item_id'];et=sel['history__event_type'];a=int(sub[0,3]);b=int(sub[-1,3]+sub[-1,4])
        np.testing.assert_array_equal(one.list.len().fill_null(0).to_numpy(),sub[:,4])
        np.testing.assert_array_equal(et.list.len().fill_null(0).to_numpy(),sub[:,4])
        nz=pl.Series(sub[:,4]>0)
        np.testing.assert_array_equal(one.filter(nz).explode().to_numpy(),items[a:b])
        np.testing.assert_array_equal(et.filter(nz).explode().to_numpy(),types[a:b])
        size+=b-a
    return dict(raw_train_shards=8,events_compared_raw_item_and_type=size)


def sample(meta,items):
    rng=np.random.default_rng(76238);terms=np.load(TERM,mmap_mode='r');table=np.load(GLOBAL,mmap_mode='r')
    picked=[];sha={}
    for s in ('val','test'):
        vhash=hashlib.sha256()
        for k in range(64):
            v=np.load(WORK/f'{s}-{k:03d}.npy',mmap_mode='r');vhash.update(v.tobytes())
            if k not in (3,17,38,52):continue
            iid,u,t,off=(arr(s,k,key) for key in ('iid','uid','timestamp','offset'))
            totals=v.sum(axis=1);diff=np.flatnonzero(np.any(v!=table[np.searchsorted(terms,iid)],axis=1))
            inds=[rng.choice(len(iid),size=4,replace=False),np.argsort(totals,kind='stable')[-3:],diff[:4]]
            for n in range(10):
                seen=np.flatnonzero(v[:,n]);inds.append(rng.choice(seen,size=min(2,len(seen)),replace=False))
            for r in np.unique(np.concatenate(inds)):
                f=np.searchsorted(off[1:],r,'right')
                picked.append((s,int(iid[r]),int(u[f]),int(t[f]),v[r].copy()))
        card=json.loads((HERE/('build.json' if s=='val' else 'build-test.json')).read_text())
        if card['feature_sha256']!=vhash.hexdigest():raise ValueError('Official matrix hash mismatch')
        sha[s]=vhash.hexdigest()
    return picked,sha


def direct(picked,meta,items,types):
    from collections import defaultdict
    byid=defaultdict(list)
    for i,row in enumerate(picked):byid[row[1]].append(i)
    bits=(1<<20)-1;allowed=np.zeros(bits+1,bool);allowed[np.asarray(list(byid))&bits]=True
    rows=np.zeros((len(picked),10),'i8')
    owns=np.zeros_like(rows)
    starts=np.ascontiguousarray(meta[:,3])
    for start in range(0,len(items),1<<20):
        subset=items[start:start+(1<<20)]
        potential=np.flatnonzero(allowed[subset&bits]);sig=np.fromiter((int(subset[i]) in byid for i in potential),bool,len(potential))
        index=potential[sig]+start
        if len(index)==0:continue
        src=np.searchsorted(starts,index,'right')-1
        for e,j in zip(index.tolist(),src.tolist()):
            cid=int(items[e]); kind=int(types[e])-1
            for k in byid[cid]:
                _,_,u,t,_=picked[k]
                if meta[j,0]<=0 or meta[j,1]>=t:raise ValueError('Future or anonymous source in independent scan')
                if u==meta[j,0]:owns[k,kind]+=1
                else:rows[k,kind]+=1
    a=np.stack([r[-1] for r in picked]);np.testing.assert_array_equal(rows,a)
    result={}
    for s in ('val','test'):
        use=np.array([r[0]==s for r in picked]);removed=owns[use]
        if removed.sum()==0 or not np.all(rows[use].sum(axis=0)>0):raise ValueError('Coverage audit is degenerate')
        result[s]=dict(rows=int(use.sum()),positive_type_cells=int((rows[use]>0).sum()),
                       rows_with_self_removed=int((removed.sum(axis=1)>0).sum()),
                       own_excluded_by_type=removed.sum(axis=0).tolist(),
                       highest_unclipped_count=int(rows[use].sum(axis=1).max()),max_count_error=0)
    return result


def main():
    begin=time.monotonic()
    catalog=json.loads(history.CARD.read_text())
    items=np.memmap(history.ITEMS,dtype='i4',mode='r');types=np.memmap(TYPES,dtype='u1',mode='r')
    meta=np.memmap(history.META,dtype='i4',mode='r').reshape(-1,5)
    proof=check_source(meta,items,types,catalog)
    rows,hashes=sample(meta,items)
    matches=direct(rows,meta,items,types)
    hashes_table=json.loads(TABLE.read_text())
    for label,path in [('keys_sha',TERM),('count_sha',GLOBAL)]:
        if hashlib.sha256(np.load(path,mmap_mode='r').view('u1')).hexdigest()!=hashes_table[label]:
            raise ValueError('Stored catalog differs')
    report=dict(source=proof,independent_replay=matches,feature_sha256=hashes,seconds=time.monotonic()-begin,
                total_workspace_bytes=sum(f.stat().st_size for f in WORK.iterdir() if f.is_file()))
    atomic_json(HERE/'verified.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
