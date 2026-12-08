"""Match prior converted and skipped exposures to the very same listing."""
import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-item-response-context')
ROOT=Path('/tmp/avito-sequential-transducer')
CROSS=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
IDS=Path('/tmp/avito-supervised-item-identity/crossed-context/ref-ids.npy')
CUTOFF=1789603200
TAGS=['late-same','late-diff','late-same-near','late-diff-near']
DT=np.dtype([('item','<i4'),('doc','<i4'),('pos','<i2'),('size','<i2'),('cat','i1'),('target','i1'),('x','<f4',(5,))])


def save(name,obj):
    path=HERE/(name+'.partial')
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    os.replace(path,HERE/(name+'.json'))


def source():
    WORK.mkdir(exist_ok=True)
    ids=np.unique(np.concatenate([np.load(IDS),*[np.load(CROSS/tag/'item.npy') for tag in TAGS]]))
    np.save(WORK/'ids.npy',ids)
    lookup=np.full(int(ids[-1])+1,-1,'i4');lookup[ids]=np.arange(len(ids),dtype='i4')
    allofficial=np.unique(np.concatenate([np.load(p) for split in ['val','test'] for p in (ROOT/split).glob('*/uid.npy')]))
    crossed=np.unique(np.concatenate([np.load(CROSS/tag/'uid.npy') for tag in TAGS]))
    ban=np.unique(np.r_[allofficial[allofficial>0],crossed[crossed>0]])
    f=pl.read_parquet('/tmp/avito-shared-assortment/donors.parquet').select('feed_id','timestamp','user_id')
    keep=~np.isin(f['user_id'].to_numpy(),ban)&(f['user_id'].to_numpy()>0)&(f['timestamp'].to_numpy()<CUTOFF)
    f=f.filter(pl.Series(keep));feed=f['feed_id'].to_numpy();time=f['timestamp'].to_numpy()
    assert f['user_id'].n_unique()==len(feed)==len(np.unique(feed))
    byfeed=np.full(int(feed.max())+1,-1,'i4');byfeed[feed]=np.arange(len(feed),dtype='i4')
    np.savez(WORK/'docs.npz',feed=feed,time=time,uid=f['user_id'].to_numpy())
    dest=WORK/'observations.bin';count=cases=donors=0
    with dest.open('wb') as out:
        for k in range(512):
            p=ROOT/'train'/f'{k:03d}'
            def get(key):return np.load(p/(key+'.npy'),mmap_mode='r')
            off=get('offset');ii=get('iid');y=get('target');pos=get('pos');fid=get('feed')
            length=np.diff(off);own=np.repeat(np.arange(len(length),dtype='i4'),length)
            jdoc=np.where(fid<=feed.max(),byfeed[fid.clip(0,len(byfeed)-1)],-1)
            founders=jdoc>=0;donors+=int(founders.sum())
            np.testing.assert_array_equal(time[jdoc[founders]],get('timestamp')[founders])
            q=np.flatnonzero(founders[own]&(ii>0)&(ii<len(lookup)))
            local_id=lookup[ii[q]];q=q[local_id>=0]
            last=np.maximum.reduceat(pos,off[:-1]);edge=np.where(last<30,last-2,last)
            reached=np.maximum.reduceat(np.where(y>0,pos,-1),off[:-1])
            j=own[q];position=pos[q];ok=(position>0)&(position<last[j])&(position!=edge[j])&((y[q]>0)|(position<reached[j]))
            q=q[ok];j=j[ok];rows=np.empty(len(q),DT)
            rows['item']=lookup[ii[q]];rows['doc']=jdoc[j];rows['pos']=pos[q];rows['size']=length[j]
            rows['cat']=get('cat')[q];rows['target']=y[q];rows['x']=get('x')[q]
            rows.tofile(out);count+=len(rows);cases+=int(y[q].sum())
            if (k+1)%64==0:print('scanned',k+1,'observations',count,flush=True)
    assert donors==len(feed)
    return dict(donors=donors,counts=count,case_candidates=cases,ids=len(ids),cutoff=CUTOFF,
                first_timestamp=int(time.min()),last_timestamp=int(time.max()),banned_known_uids=len(ban),
                late_source_uids=len(crossed),official_count=len(allofficial[allofficial>0]))


def match():
    ids=np.load(WORK/'ids.npy');raw=np.memmap(WORK/'observations.bin',dtype=DT,mode='r');time=np.load(WORK/'docs.npz')['time']
    order=np.argsort(raw['item'],kind='stable').astype('i4')
    off=np.r_[np.int64(0),np.cumsum(np.bincount(raw['item'],minlength=len(ids)),dtype='i8')]
    # Compact contiguous native records for repeated, listing-conditioned searches.
    store=WORK/'grouped.bin';dst=np.memmap(store,dtype=DT,mode='w+',shape=(len(raw),))
    for a in range(0,len(raw),600000):dst[a:a+600000]=raw[order[a:a+600000]]
    dst.flush();del order
    out=np.full(len(raw),-1,'i4')
    so=WORK/'matching.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-fopenmp','-shared',str(HERE/'match.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));lib.match.argtypes=[ctypes.c_int,*[ctypes.c_void_p]*4]
    lib.match(len(ids),off.ctypes.data,dst.ctypes.data,time.ctypes.data,out.ctypes.data)
    case=np.flatnonzero(out>=0);control=out[case]
    assert len(control)==len(np.unique(control))
    np.savez(WORK/'matches.npz',case=case.astype('i4'),control=control)
    del raw,dst
    return case,control


def aggregate(c,q):
    ids=np.load(WORK/'ids.npy'); docs=np.load(WORK/'docs.npz')
    raw=np.memmap(WORK/'grouped.bin',dtype=DT,mode='r')
    ca,co=raw[c],raw[q]
    assert np.all(ca['item']==co['item']) and np.all(ca['doc']!=co['doc']) and np.all(ca['target']==1) and np.all(co['target']==0)
    times=docs['time'];gap=abs(times[ca['doc']]-times[co['doc']]);posgap=abs(ca['pos']-co['pos'])
    assert gap.max()<=86400 and posgap.max()<=5
    id=ca['item'];n=np.bincount(id,minlength=len(ids)).astype('i4')
    delta=ca['x']-co['x'];mid=(ca['x']+co['x'])*.5
    ct=ca['cat'].astype('i4').clip(0,127)
    sign=np.random.default_rng(8964213).choice(np.array([-1.,1.],'f4'),size=len(id))
    arrays={}
    records={'pairs':len(c),'unique_supported_items':int((n>0).sum()),'at_least_2_pairs':int((n>=2).sum()),'at_least_4_pairs':int((n>=4).sum()),
             'median_gap_hours':float(np.median(gap)/3600),'mean_abs_position_gap':float(posgap.mean()),'same_position':float(np.mean(posgap==0)),
             'same_category':float(np.mean(ca['cat']==co['cat'])),'distinct_buyers':len(np.unique(np.r_[ca['doc'],co['doc']])),
             'changed_sham_pairs':int((sign<0).sum())}
    support=np.unique(id);group=np.searchsorted(support,id);k=len(support)
    cat_size=np.bincount(ct,minlength=128).clip(1);sg=np.bincount(group,minlength=k)
    # The donor category reference is averaged across matched cases, separately for each shuffled arm.
    for name,x in [('mid',mid),('true',delta),('sham',sign[:,None]*delta)]:
        cat_mu=np.stack([np.bincount(ct,weights=v,minlength=128)/cat_size for v in x.T],axis=1).astype('f4')
        avg=np.stack([np.bincount(group,weights=v,minlength=k)/sg for v in x.T],axis=1).astype('f4')
        arrays[name]=avg;arrays[name+'_cat']=cat_mu
    arrays.update(ids=ids[support],n=n[support],scale=np.sqrt((delta.astype('f8')**2).mean(0)).clip(.035).astype('f4'))
    np.savez(WORK/'bank.npz',**arrays)
    records['field_rms_pair_delta']=arrays['scale'].tolist()
    return records


if __name__=='__main__':
    import sys
    if '--resume' in sys.argv:meta=json.loads((HERE/'inventory.json').read_text())
    else:meta=source();save('inventory',meta)
    c,q=match()
    save('matched',{**meta,**aggregate(c,q)})
