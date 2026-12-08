"""Enumerate the original buyer-excluded ID edges and recover full event labels at both ends."""
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl

from ...data import FILES,SHARED
from ...release.features import OUT,VAL
from ...recent.data import WORK as RECENT

HERE=Path(__file__).resolve().parent;WORK=Path('/tmp/avito-typed-transaction-roles')
QUERY=OUT['val'];BANKS={'old':(QUERY,SHARED/'donors.parquet'),'recent':(RECENT/'val',RECENT/'donors.parquet')}
H=['history__item_id','history__event_type','history__event_source','history__category_id']


def save(path,v):
    tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def ar(p,k):return np.load(p/(k+'.npy'),mmap_mode='r')


def enumerate_links():
    WORK.mkdir(exist_ok=True);lib=WORK/'links.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'links.cpp'),'-o',str(lib)],check=True)
    f=ctypes.CDLL(str(lib)).links;f.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_char_p];f.restype=ctypes.c_int64
    qo,items,ho,hist=[ar(QUERY,k) for k in ('query_off','query_item','hist_off','history')];stats={}
    for name,(p,roster) in BANKS.items():
        ptr,dd,ex=[ar(p,k) for k in ('indptr','docs','excluded_doc')];n=pl.scan_parquet(roster).select(pl.len()).collect().item()
        dest=WORK/(name+'.bin');temp=dest.with_suffix('.partial')
        amount=f(len(ex),n,*[a.ctypes.data for a in (qo,items,ho,hist,ptr,dd,ex)],bytes(temp));assert amount>=0;temp.replace(dest)
        links=np.memmap(dest,dtype='i4',mode='r').reshape(-1,3);assert len(links)==amount
        got=np.bincount(links[:,0],minlength=len(items))>0;expected=np.fromfile(p/'flags.bin','u1').reshape(-1,2)[:,0]>0
        np.testing.assert_array_equal(got,expected)
        stats[name]=dict(rows=amount,donors_supporting=int(len(np.unique(links[:,1]))),witnessed_candidates=int(got.sum()),previous_witness_mismatches=0)
    save(WORK/'edges.json',stats);print('EDGES',stats,flush=True)


def snapshot():
    terms=ar(QUERY,'terms');query_rows=ar(QUERY,'query_item');query_hist=ar(QUERY,'history')
    qo,ho=ar(QUERY,'query_off'),ar(QUERY,'hist_off')
    val=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_id','timestamp',*H]).sort('feed_id')
    anchor_owner=np.repeat(np.arange(len(val),dtype='i4'),np.diff(ho));row_owner=np.repeat(np.arange(len(val),dtype='i4'),np.diff(qo))
    matches=[]
    for bank,(_,parent) in BANKS.items():
        links=np.memmap(WORK/(bank+'.bin'),dtype='i4',mode='r').reshape(-1,3);df=pl.read_parquet(parent,columns=['doc','user_id','timestamp','feed_id']).sort('doc');np.testing.assert_array_equal(df['doc'],np.arange(len(df)))
        row,doc,h=links.T;dest=pl.DataFrame(dict(bank=np.full(len(row),len(matches),'i1'),row=row,source_feed=df['feed_id'].to_numpy()[doc],
            anchor=terms[query_hist[h]],candidate=terms[query_rows[row]],query_h=h,query=row_owner[row]))
        assert np.array_equal(anchor_owner[h],row_owner[row])
        assert df['timestamp'].max()<val['timestamp'].min()
        assert not np.any(df['user_id'].to_numpy()[doc]==val['user_id'].to_numpy()[anchor_owner[h]])
        matches.append(dest)
    edges=pl.concat(matches);wanted=edges['source_feed'].unique().implode()
    raw=pl.scan_parquet(FILES).select('feed_id','timestamp',*H).filter(pl.col('feed_id').is_in(wanted)).collect().sort('feed_id')
    raw.write_parquet(WORK/'donor.parquet',compression='zstd');val.write_parquet(WORK/'recipient.parquet',compression='zstd');edges.write_parquet(WORK/'edges.parquet',compression='zstd')
    print('SNAPSHOTS',len(raw),len(edges),flush=True)


if __name__=='__main__':enumerate_links();snapshot()
