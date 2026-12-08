"""Verify samples against all independent raw train histories, exposures and users."""
import argparse
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import polars as pl

from .build import HERE, WORK, ROLE, WIDTH, ORIGIN, arr, atomic_json, inventory
from .features import compute, PopulationBlock
from ...sequential_transducer.data import Shard


def audit_samples():
    samples=[]
    for split,part in [('train',0),('train',63),('val',7),('val',51)]:
        n=arr(split,part,'size');t=arr(split,part,'timestamp');u=arr(split,part,'uid')
        usable=np.flatnonzero((u>0)&(n>=35)&(n<=140)); order=usable[np.argsort(t[usable],kind='stable')]
        chosen=order[np.array([0,3,6,9,12])*((len(order)-1)//12)]
        f=arr(split,part,'feed');off=arr(split,part,'offset');iid=arr(split,part,'iid');hid=arr(split,part,'hid')
        for j in chosen:
            samples.append(dict(split=split,part=part,local=int(j),feed=int(f[j]),uid=int(u[j]),t=int(t[j]),
                             items=iid[off[j]:off[j+1]].tolist(),anchors=hid[j,:32].tolist()))
    return samples


def references():
    samples=audit_samples(); terms=np.unique([i for s in samples for i in s['items']+s['anchors'] if i>0])
    selected=np.zeros(1<<27,dtype=bool);selected[terms]=True
    excluded=np.load('/tmp/avito-production-budget-audit/excluded.npy')
    is_excluded=np.zeros(1<<22,dtype=bool);is_excluded[excluded]=True;is_excluded[0]=True
    ref={role:{int(k):{} for k in terms} for role in ROLE}
    start=perf_counter()
    for part,path in sorted(inventory('train').items()):
        r=pl.read_parquet(path,columns=['user_id','timestamp','item_id','history__item_id'])
        u=r['user_id'].to_numpy();t=r['timestamp'].to_numpy()
        for role,c in [('history','history__item_id'),('shown','item_id')]:
            col=r[c]; n=col.list.len().fill_null(0).to_numpy();flat=col.filter(pl.Series(n>0)).explode().to_numpy()
            assert flat.min(initial=0)>=0 and flat.max(initial=0)<len(selected)
            found=np.flatnonzero(selected[flat]);docs=np.searchsorted(n.cumsum(),found,side='right')
            keep=~is_excluded[u[docs]]; found=found[keep]; docs=docs[keep]
            for key,buyer,when in zip(flat[found].tolist(),u[docs].tolist(),t[docs].tolist()):
                d=ref[role][key];old=d.get(buyer)
                if old is None or when<old:d[buyer]=when
        if part%128==127: print('raw audit',part+1,flush=True)
    file=WORK/'raw-audit.npz';out={}
    for role,bag in ref.items():
        out[role]=np.asarray([(i,b,t) for i,donors in bag.items() for b,t in donors.items()],dtype='i4').reshape(-1,3)
    np.savez_compressed(file,**out)
    atomic_json(WORK/'audit-samples.json',dict(samples=samples,terms=len(terms),scanned=512,seconds=perf_counter()-start))


def verify():
    with np.load(WORK/'raw-audit.npz') as z:
        ref={role:{} for role in ROLE}
        for role in ROLE:
            for i,u,t in z[role]:ref[role].setdefault(int(i),{})[int(u)]=int(t)
    raw=json.loads((WORK/'audit-samples.json').read_text())
    total=0;witnesses=0;days=set();exclusions=0;cut_omits=0;errors=[]
    for s in raw['samples']:
        part=s['part']; split=s['split']; own=s['uid']; t=s['t']; cut=ORIGIN+(t-ORIGIN)//WIDTH*WIDTH;days.add(cut)
        def buyers(role,item):
            return {u for u,seen in ref[role].get(item,{}).items() if u!=own and seen<cut}
        buckets=[set() for _ in range(3)]
        anchor_sets={a:buyers('history',a) for a in set(s['anchors']) if a>0}
        for a,donors in anchor_sets.items():
            buckets[int(len(donors)>4)+int(len(donors)>32)].add(a)
        x=[];numerators=[];denominators=[]
        for item in s['items']:
            h=buyers('history',item);sh=buyers('shown',item)
            counts=[]
            for anchors in buckets:
                combined=set().union(*(anchor_sets[a] for a in anchors if a!=item));counts.append(len(combined&h))
            numerators.append(1+len(h));denominators.append(1+len(sh))
            logs=np.log1p([len(h),len(sh)])
            x.append([*logs,logs[0]-logs[1],0,0,0,*np.log1p(counts),int(any(counts))]);witnesses+=int(any(counts))
            for role in ROLE:
                donors=ref[role].get(item,{})
                exclusions+=int(own in donors and donors[own]<cut)
                cut_omits+=sum(cut<=clock<t for clock in donors.values())
        expected=np.asarray(x,np.float32)
        # Ties in ratios are compared after the float32 per-field logs used by the native scorer.
        expected[:,2]=expected[:,0]-expected[:,1]
        for k in range(3):
            v=expected[:,k];expected[:,3+k]=((v[None,:]<v[:,None]).sum(1)+.5*(v[None,:]==v[:,None]).sum(1))/len(v)
        actual=compute(split,part,[s['local']]);err=np.max(abs(actual-expected),axis=0)
        np.testing.assert_allclose(actual[:,:3],expected[:,:3],atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(actual[:,3:5],expected[:,3:5],atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(actual[:,6:],expected[:,6:],atol=1e-6,rtol=1e-6)
        numerator=np.asarray(numerators,dtype='i8');denominator=np.asarray(denominators,dtype='i8')
        left=numerator[:,None]*denominator[None,:];right=left.T
        expected[:,5]=((left>right).sum(1)+.5*(left==right).sum(1))/len(left)
        np.testing.assert_array_equal(actual[:,5],expected[:,5]);err=np.max(abs(actual-expected),axis=0)
        errors.append(err.tolist());total+=len(expected)
    result=dict(raw_source_shards=raw['scanned'],target_feeds=len(raw['samples']),target_rows=total,
                raw_terms=raw['terms'],time_windows=len(days),rows_with_witness=witnesses,
                own_history_or_exposure_occurrences_removed=exclusions,within_interval_events_excluded=cut_omits,
                max_absolute_difference_independent_double_logs=np.max(errors,axis=0).tolist(),
                feature_order='history,shown,ratio,ranks of previous three,three covisits,binary')
    # Read the training-facing padded interface, including padding sentinels, for two real feeds.
    for split in ('train','val'):
        sample=next(s for s in raw['samples'] if s['split']==split);sh=Shard(split,sample['part']); rows=[sample['local'],0]
        # Avoid triggering an unrelated shard scan when the check is invoked before the planned pool.
        expected=compute(split,sample['part'],rows).astype(np.float16).astype(np.float32)
        actual=PopulationBlock(sh,'cpu').batch(rows).numpy(); valid=np.arange(actual.shape[1])[None,:]<sh.size[rows,None]
        np.testing.assert_array_equal(actual[valid],expected);np.testing.assert_array_equal(actual[~valid],0.)
    atomic_json(HERE/'audit.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['collect','verify']);cmd=parser.parse_args().step
    references() if cmd=='collect' else verify()
