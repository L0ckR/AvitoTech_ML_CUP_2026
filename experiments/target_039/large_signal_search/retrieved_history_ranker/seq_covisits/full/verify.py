"""Audit latest buyers, sampled raw snapshots, and native covisit scores with direct Python searches."""
import argparse
import hashlib
import json
import time

import numpy as np
import polars as pl

from ..build import arr,atomic_json,inventory,reader
from ..verify import cap_fixture
from .source import CARD,HERE,ITEMS,META,WORK


def check_roster(meta,items,state):
    train=inventory('train')
    chunks=[np.column_stack([arr('train',k,c) for c in ('uid','timestamp','feed')]) for k in sorted(train)]
    rows=np.concatenate(chunks);rows=rows[rows[:,0]>0]
    order=np.lexsort((rows[:,2],rows[:,1],rows[:,0]));rows=rows[order];del order,chunks
    latest=rows[np.r_[rows[:-1,0]!=rows[1:,0],True]]
    np.testing.assert_array_equal(meta[np.argsort(meta[:,0]),:3],latest)
    starts=np.r_[0,np.cumsum([r[0] for r in state['records']],dtype='i8')]
    count=0
    for k in sorted(np.random.default_rng(83423).choice(512,8,replace=False)):
        off,h=reader(train,'train',int(k));feed=arr('train',k,'feed');raw_ids=np.argsort(feed)
        part=meta[starts[k]:starts[k+1]];loc=raw_ids[np.searchsorted(feed[raw_ids],part[:,2])]
        np.testing.assert_array_equal(feed[loc],part[:,2])
        np.testing.assert_array_equal(np.diff(off)[loc],part[:,4])
        for row,local in zip(part,loc):
            a,b=map(int,row[3:]);np.testing.assert_array_equal(items[a:a+b],h[off[local]:off[local+1]]);count+=b
    return dict(raw_donor_shards=len(train),distinct_owners=len(latest),sample_raw_shards=8,sample_raw_events=count)


def reference_values(meta,items,split):
    rng=np.random.default_rng(138)
    target=inventory(split)
    bank=[]
    donor_order=np.argsort(meta[:,0]); donor_ids=meta[donor_order,0]
    # Include both blind rows and a coverage-stratified sample of seen, near, very popular and possible capped candidates.
    for k in (0,12,33,63):
        x=np.load(WORK/f'{split}-{k:03d}.npy',mmap_mode='r');off,h=reader(target,split,k)
        idx=arr(split,k,'iid');co=arr(split,k,'offset');uid=arr(split,k,'uid');t=arr(split,k,'timestamp')
        seen=np.flatnonzero(x[:,1]);near=np.flatnonzero(x[:,0])
        own_rows=[]
        for f,owner in enumerate(uid):
            pos=np.searchsorted(donor_ids,owner)
            if pos==len(donor_ids) or donor_ids[pos]!=owner:continue
            row=meta[donor_order[pos]]
            own_history=items[row[3]:row[3]+row[4]]
            matched=np.flatnonzero(np.isin(idx[co[f]:co[f+1]],own_history))
            own_rows.extend((co[f]+matched).tolist())
            if len(own_rows)>=3:break
        selected=np.unique(np.r_[rng.choice(len(x),5,replace=False),rng.choice(seen,5,replace=False),
                                 rng.choice(near,5,replace=False),np.argsort(x[:,1],kind='stable')[-4:],
                                 np.asarray(own_rows[:3],dtype='i4')])
        for i in selected:
            f=int(np.searchsorted(co[1:],i,side='right'))
            weights={}
            for a,item in enumerate(h[off[f]:off[f+1]].tolist()):
                if item>0:weights.setdefault(item,a)
            bank.append((int(idx[i]),int(uid[f]),int(t[f]),weights,x[i].copy()))
    occ={c:[] for c,*_ in bank}
    bits=(1<<20)-1;prefilter=np.zeros(bits+1,bool);prefilter[np.array(list(occ),'i4')&bits]=True
    for start in range(0,len(items),1<<20):
        part=items[start:start+(1<<20)];possible=np.flatnonzero(prefilter[part&bits])
        for row in possible:
            c=int(part[row])
            if c in occ:occ[c].append(start+int(row))
    starts=np.ascontiguousarray(meta[:,3])
    owners_removed=future_removed=cap_count=0;max_error=0.;seen=near=0
    for cid,user,t,own,native in bank:
        entries=np.asarray(occ[cid],dtype='i4')
        seq=np.searchsorted(starts,entries,side='right')-1;idx=entries-starts[seq]
        mask=(meta[seq,0]!=user)&(meta[seq,1]<t); owners_removed+=int((meta[seq,0]==user).sum())
        future_removed+=int((meta[seq,1]>=t).sum());seq,idx=seq[mask],idx[mask]
        if len(seq)>3000:
            keep=np.lexsort((idx,-meta[seq,2],-meta[seq,1]))[:3000]
            seq,idx=seq[keep],idx[keep];cap_count+=1
        total=0.;recent=False
        if own:
            for seq_id,at in zip(seq.tolist(),idx.tolist()):
                row=meta[seq_id];begin,end=max(0,at-20),min(int(row[4]),at+21)
                for position,anchor in enumerate(items[row[3]+begin:row[3]+end].tolist(),begin):
                    if anchor!=cid and anchor in own:
                        total+=(.95**own[anchor])/abs(position-at);recent|=own[anchor]<32
        counted=len(seq) if own else 0
        truth=np.array([total,counted,total/np.sqrt(1+counted),float(recent)],'f4')
        max_error=max(max_error,float(np.abs(native-truth).max()))
        np.testing.assert_array_equal(native,truth)
        seen+=counted>0;near+=total>0
    if owners_removed==0:raise ValueError('The real-row audit did not exercise owner exclusion')
    return dict(rows=len(bank),distinct_candidate_ids=len(occ),seen=int(seen),near=int(near),
                real_rows_over_cap=cap_count,own_removed=owners_removed,future_removed=future_removed,
                max_absolute_float32_error=max_error)


def official_keys(split):
    paths=inventory(split);digest=hashlib.sha256();feed_count=candidate_count=0
    for k,path in sorted(paths.items()):
        frame=pl.read_parquet(path,columns=['feed_id','item_id'],parallel='none',low_memory=True)
        candidates=frame['item_id'];sizes=candidates.list.len().to_numpy();flat=candidates.explode().to_numpy()
        f=frame['feed_id'].to_numpy()
        np.testing.assert_array_equal(f,arr(split,k,'feed'))
        np.testing.assert_array_equal(sizes,arr(split,k,'size'))
        np.testing.assert_array_equal(flat,arr(split,k,'iid'))
        rows=np.column_stack((np.repeat(f,sizes),flat)).astype('<i4',copy=False)
        digest.update(rows.tobytes());feed_count+=len(f);candidate_count+=len(flat)
    return dict(feeds=feed_count,rows=candidate_count,native_feed_item_order_sha256=digest.hexdigest())


def main(split):
    begin=time.monotonic()
    state=json.loads(CARD.read_text())
    meta=np.memmap(META,dtype='i4',mode='r').reshape(-1,5)
    items=np.memmap(ITEMS,dtype='i4',mode='r')
    result=dict(roster=check_roster(meta,items,state),scores=reference_values(meta,items,split),
                raw_keys=official_keys(split),filter_fixture=cap_fixture())
    v=hashlib.sha256(); out=HERE/('build.json' if split=='val' else 'build-test.json')
    for k in range(64):
        v.update(np.load(WORK/f'{split}-{k:03d}.npy',mmap_mode='r').tobytes())
    card=json.loads(out.read_text())
    if card['feature_sha256']!=v.hexdigest() or card['latest_donor_time']>=card['earliest_query_time']:
        raise ValueError('Source hash changed or the time cutoff does not hold')
    result.update(seconds=time.monotonic()-begin,split=split,feature_sha256=v.hexdigest(),
                  latest_donor_time=card['latest_donor_time'],earliest_query_time=card['earliest_query_time'])
    dest=HERE/('verified.json' if split=='val' else 'verified-test.json')
    atomic_json(dest,result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--split',choices=('val','test'),default='val')
    main(parser.parse_args().split)
