"""Read all published history slots for buyers with a potential consecutive snapshot."""
import ctypes
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import polars as pl
from ...sequential_transducer.data import ROOT
from ...sequential_transducer.stage import inventory

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-positive-observability')
CUT=1789603200
HIST=('history__item_id','history__category_id','history__event_type','history__event_source')
FIELDS=('feed','uid','timestamp','offset','iid','idx','cat','pos','target','size')
CONTEXT=('next_shard','next_local','next_timestamp','gap_seconds','added_count','overlap_count','menu_status','split')
MENU={0:'no subsequent snapshot',1:'unique full-overlap alignment',2:'anonymous user',3:'excluded official user',
      4:'ambiguous repeated timestamp',5:'older prefix shorter than 8 or fewer than three IDs',6:'no matching anchor',
      7:'multiple matching anchors',8:'fewer than 16 shared events',9:'different events in shared suffix',
      10:'new suffix extends beyond older snapshot'}
STATUS={0:'original target zero',1:'unique new exact item',2:'absent from complete observed increment',
        3:'ambiguous or repeated item',4:'no trusted snapshot alignment',5:'anonymous or official buyer'}


def write(path,d):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def load_shard(part,fields):
    p=ROOT/'train'/f'{part:03d}'
    return [np.load(p/(k+'.npy'),mmap_mode='r') for k in fields]


def main():
    WORK.mkdir(exist_ok=True)
    data=[load_shard(p,('feed','uid','timestamp')) for p in range(512)]
    f,u,t=[np.concatenate([d[j] for d in data]) for j in range(3)]
    special=np.unique(np.concatenate([np.load(q) for section in ('val','test') for q in (ROOT/section).glob('[0-9][0-9][0-9]/uid.npy')]))
    banned=np.isin(u,special[special>0])
    eligible=np.flatnonzero((u>0)&~banned)
    order=eligible[np.lexsort((f[eligible],t[eligible],u[eligible]))]
    ties=np.zeros(len(f),bool)
    runs=(u[order[1:]]==u[order[:-1]])&(t[order[1:]]==t[order[:-1]])
    ties[order[:-1][runs]]=1;ties[order[1:][runs]]=1
    succ=np.full(len(f),-1,'i4')
    same=u[order[1:]]==u[order[:-1]]
    succ[order[:-1][same]]=order[1:][same]
    menu=np.zeros(len(f),'i1');menu[u<=0]=2;menu[banned]=3
    with_next=succ>=0
    menu[ties|(with_next&ties[succ])]=4
    valid=with_next&(menu==0)
    ids=np.flatnonzero(valid);nexts=succ[ids]
    assert (t[nexts]>t[ids]).all() and (u[nexts]==u[ids]).all()
    unseen=~np.isin(u,np.unique(u[(t<CUT)&(u>0)]))
    split=np.zeros(len(f),'i1');split[ids[t[nexts]<CUT]]=1;split[ids[(t[ids]>=CUT)&unseen[ids]]]=2
    starts=np.r_[0,np.cumsum([len(row[0]) for row in data])]
    used=np.unique(np.r_[ids,nexts]);look=np.full(len(f),-1,'i4');look[used]=np.arange(len(used))
    np.savez(WORK/'roster.npz',f=f,uid=u,time=t,succ=succ,menu=menu,split=split,starts=starts,look=look,ids=ids)
    hist=np.lib.format.open_memmap(WORK/'history-tokens.npy',mode='w+',dtype='u8',shape=(len(used),256))
    length=np.zeros(len(used),'i2');paths=inventory('train')
    for p in range(512):
        idx=used[(used>=starts[p])&(used<starts[p+1])]
        if not len(idx):continue
        local=idx-starts[p];slot=look[idx]
        raw=pl.read_parquet(paths[p],columns=['feed_id',*HIST]);np.testing.assert_array_equal(raw['feed_id'].to_numpy(),f[starts[p]:starts[p+1]])
        raw=raw[local];n=raw[HIST[0]].list.len().to_numpy().astype('i4');assert n.max()<=256
        flat=[raw[k].explode().drop_nulls().to_numpy().astype('u8') for k in HIST]
        assert all(len(col)==n.sum() for col in flat)
        tokens=(flat[0]&0xffffffff)|((flat[1]&255)<<32)|((flat[2]&255)<<40)|((flat[3]&255)<<48)
        offset=np.r_[0,np.cumsum(n)];row=np.repeat(np.arange(len(n)),n)
        cols=np.arange(len(row))-np.repeat(offset[:-1],n)
        hist[slot[row],cols]=tokens;length[slot]=n
        if (p+1)%128==0:print('raw',p+1,flush=True)
    hist.flush();np.save(WORK/'history-length.npy',length)
    write(WORK/'stage.json',dict(feeds=len(f),candidate_links=len(ids),source_snapshots=len(used),source_input_shards=512,
                                  raw_history_events=int(length.sum()),cut=CUT,stored_fixture='full published lists up to 256'))
if __name__=='__main__':main()
