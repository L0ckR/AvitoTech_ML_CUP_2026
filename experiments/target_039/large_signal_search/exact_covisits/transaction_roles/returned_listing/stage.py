"""Observe actual donor choices on a displayed candidate previously in their own full history."""
from pathlib import Path
import ctypes
import json
import os
import subprocess

import numpy as np
import polars as pl

from ....sequential_transducer.stage import inventory
from ....sequential_transducer.data import ROOT as STAGE
from ....supervised_item_identity.trajectory_choice.data import load

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-returned-listing')
def ar(path,k):return np.load(path/(k+'.npy'),mmap_mode='r')
def save(name,v):
    tmp=HERE/(name+'.partial');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,HERE/name)


def histories(paths):
    files=inventory('train');parts=[];tot=0
    with (WORK/'history.partial').open('wb') as fh:
        for ix,stage in enumerate(paths):
            q=pl.read_parquet(files[int(stage.name)],columns=['feed_id','history__item_id'])
            np.testing.assert_array_equal(q['feed_id'],ar(stage,'feed'))
            h=q['history__item_id'];n=h.list.len().to_numpy();v=h.list.sort().explode().drop_nulls().to_numpy().astype('i4')
            assert n.sum()==len(v) and n.max()<=256
            v.tofile(fh);parts.append(n);tot+=len(v)
            if (ix+1)%128==0:print('raw',ix+1,tot,flush=True)
    os.replace(WORK/'history.partial',WORK/'history.bin')
    hp=np.r_[0,np.concatenate(parts).cumsum(dtype='i8')];np.save(WORK/'history-ptr.npy',hp)


def main():
    WORK.mkdir(exist_ok=True);paths=sorted((STAGE/'train').glob('[0-9][0-9][0-9]'));assert len(paths)==512
    if not (WORK/'history-ptr.npy').exists():histories(paths)
    hp=ar(WORK,'history-ptr');hid=np.memmap(WORK/'history.bin',mode='r',dtype='i4')
    assert len(hid)==hp[-1]
    meta={k:np.concatenate([ar(p,k) for p in paths]) for k in ('feed','uid','timestamp')}
    feed,uid,t=(meta[k] for k in ('feed','uid','timestamp'))
    datasets=[load('val'),load('test')]
    banned=np.unique(np.concatenate([d['uid'][d['uid']>0] for d in datasets]));assert len(banned)==40956
    earliest=min(int(d['time'].min()) for d in datasets);allowed=(uid>0)&~np.isin(uid,banned)&(t<earliest)
    order=np.lexsort((feed,t,uid)).astype('i4');u=uid[order];ts=t[order];step=np.arange(len(u),dtype='i4')
    a=np.empty(len(u),'i4');a[order]=np.maximum.accumulate(np.where(np.r_[True,np.diff(u)!=0],step,0))
    until=np.empty(len(u),'i4');until[order]=np.maximum.accumulate(np.where(np.r_[True,(np.diff(u)!=0)|(np.diff(ts)!=0)],step,0))
    # The range [a,until) names every snapshot strictly earlier than this one for the same buyer.
    np.savez(WORK/'roster.npz',feed=feed,uid=uid,time=t,allowed=allowed,order=order,start=a,until=until)
    assert np.intersect1d(banned,uid[allowed]).size==0 and t[allowed].max()<earliest
    dll=WORK/'find.so'
    subprocess.run(['g++','-O3','-march=native','-fopenmp','-std=c++17','-shared','-fPIC',str(HERE/'find.cpp'),'-o',str(dll)],check=True)
    func=ctypes.CDLL(str(dll)).find_returns;func.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*9;func.restype=None
    rows=[];first=0;nrows=0;positives=0;skipop=0
    for ix,p in enumerate(paths):
        off=ar(p,'offset');n=len(off)-1;i=ar(p,'iid');y=ar(p,'target');pos=ar(p,'pos')
        sz=np.diff(off);ok=allowed[first:first+n];used=np.repeat(ok,sz);pmax=np.maximum.reduceat(np.where(y>0,pos,-1),off[:-1]);last=np.maximum.reduceat(pos,off[:-1])
        nrows+=int(used.sum());positives+=int(y[used].sum());skipop+=int(((y==0)&(pos<np.repeat(pmax,sz))&used).sum())
        hit=np.zeros(len(i),'u1')
        arr=(off,i,allowed,a,until,order,hp,hid,hit);assert all(q.flags.c_contiguous for q in arr)
        func(first,n,*[q.ctypes.data for q in arr])
        found=np.flatnonzero(hit);local=np.searchsorted(off,found,side='right')-1
        if len(found):
            mat=np.column_stack((first+local,i[found],ar(p,'cat')[found],pos[found],pmax[local],last[local],y[found],hit[found])).astype('i4')
            rows.append(mat)
        first+=n
        if (ix+1)%128==0:print('search',ix+1,sum(len(x) for x in rows),flush=True)
    data=np.concatenate(rows) if rows else np.empty((0,8),'i4');np.save(WORK/'all-returns.npy',data)
    g,it,cat,pos,deep,last,y,flags=data.T
    valid=(y>0)|((y==0)&(pos<deep))
    earlier=(flags&2)>0;within=(flags&1)>0
    strict=valid&(pos>0)&(pos<last)&~((last<30)&(pos==last-2))
    report=dict(source_shards=len(paths),all_feeds=len(uid),all_nonempty_raw_history_events=len(hid),
        eligible_known_buyers=len(np.unique(uid[allowed])),eligible_feeds=int(allowed.sum()),eligible_candidate_rows=nrows,
        eligible_positive_rows=positives,eligible_zero_rows_before_deeper_positive=skipop,
        feeds_with_strictly_earlier_snapshot=int((allowed&(a<until)).sum()),known_official_buyers_excluded=len(banned),
        donor_min=int(t[allowed].min()),donor_max=int(t[allowed].max()),first_official=int(earliest),own_donor_overlap=0,
        all_returned=len(g),returned_rows_in_current_pre_history=int(within.sum()),returned_rows_in_earlier_feed_history=int(earlier.sum()),
        intersection_of_sources=int((within&earlier).sum()),exact_ids=len(np.unique(it)),unique_donors=len(np.unique(uid[g])),
        chosen=int((y>0).sum()),skipped_before_deeper=int(((y==0)&(pos<deep)).sum()),unconfirmed_skips=int((~valid).sum()),
        strict_interior_chosen=int(((y>0)&strict).sum()),strict_interior_skipped=int(((y==0)&strict).sum()))
    save('inventory.json',report);print(report,flush=True)


if __name__=='__main__':main()
