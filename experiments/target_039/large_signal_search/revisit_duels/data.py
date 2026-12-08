"""Accumulate comparison and return counts from disjoint historic buyers in all 512 shards."""
import argparse
import ctypes as ct
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from ..observed_item_conversion.data import FILES, KEY, ID, HIST, CAT, KIND, SOURCE, last
from ..exact_covisits.release.features import OUT, VAL, TEST, raw

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-revisit-duels')
INTEGER = np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
LONG = np.ctypeslib.ndpointer(dtype='i8',flags='C_CONTIGUOUS')


def collect(split, escalation=False, semantic=False):
    prefix="semantic-" if semantic else "action-" if escalation else ""
    dest=WORK/(prefix+split)
    dest.mkdir(parents=True,exist_ok=True)
    query,ids,hist,n,h=raw({'val':VAL,'test':TEST}[split])
    source=OUT[split]
    terms=np.load(source/'terms.npy')
    lookup=np.full(int(terms[-1])+1,-1,dtype='i4')
    lookup[terms]=np.arange(len(terms),dtype='i4')
    term=np.load(source/'query_item.npy')
    np.testing.assert_array_equal(term,np.where(ids>0,lookup[ids],-1))
    history=np.load(source/'history.npy')
    np.testing.assert_array_equal(history,lookup[hist])
    ho=np.load(source/'hist_off.npy').astype('i8')
    assert np.array_equal(np.diff(ho),h)
    feed=np.repeat(np.arange(len(n),dtype='i4'),n)
    if semantic:
        from .semantic.profiles import pair_histories
        ho,history,feed=pair_histories(split,query,feed)
        term=np.tile(term,2)
        code=np.load(WORK/'rq-train.npy',mmap_mode='r')
    valid=np.flatnonzero(term>=0)
    order=valid[np.argsort(term[valid],kind='stable')].astype('i4')
    co=np.r_[0,np.cumsum(np.bincount(term[valid],minlength=len(terms)))].astype('i4')
    meta=pl.scan_parquet(FILES).select(KEY,'user_id','timestamp').filter(pl.col('user_id')>0).collect()
    assert len(FILES)==512
    blocked=pl.concat([pl.scan_parquet(str(root/'*.parquet')).select('user_id').collect() for root in (VAL,TEST)]).unique()
    allowed=meta.filter(~pl.col('user_id').is_in(blocked['user_id'].implode()))
    threshold=json.loads((HERE.parent/'exact_covisits/recent/lag.json').read_text())['bank']['recent']['last_snapshot']
    full=last(allowed);early=last(allowed.filter(pl.col('timestamp')<=threshold))
    assert full['timestamp'].max()<query['timestamp'].min()
    roster=(pl.concat([full.select(KEY).with_columns(pl.lit(1).alias('period')),
                       early.select(KEY).with_columns(pl.lit(2).alias('period'))])
            .group_by(KEY).agg(pl.col('period').sum()).sort(KEY))
    keys=roster[KEY].to_numpy();bank=roster['period'].to_numpy().astype('i4')
    im=np.zeros((2,2,len(terms),5),dtype='i4')
    qm=np.zeros((2,2,len(term),3),dtype='i4')
    lib=dest/'collect.so'
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(HERE/'collect.cpp'),'-o',str(lib)],check=True)
    call=ct.CDLL(str(lib)).collect
    call.argtypes=[ct.c_int]*5+[INTEGER]*12+[LONG]+[INTEGER]*3
    call.restype=None
    total=events=0
    for j,path in enumerate(FILES):
        cols=[HIST,CAT,KIND,SOURCE]+(['history__item_id__embedding_idx'] if semantic else [])
        d=pl.read_parquet(path,columns=[KEY,*cols])
        k=d[KEY].to_numpy();ix=np.searchsorted(keys,k)
        good=(ix<len(keys))&(keys[ix.clip(max=len(keys)-1)]==k)
        d=d.filter(pl.Series(good));ix=ix[good]
        off=np.r_[0,d[HIST].list.len().fill_null(0).to_numpy().cumsum()].astype('i4')
        assert np.diff(off).max(initial=0)<=256
        fields=[np.ascontiguousarray(d[c].explode(empty_as_null=False,keep_nulls=False).fill_null(-1).to_numpy(),dtype='i4')
                for c in cols]
        assert all(len(x)==off[-1] for x in fields)
        if semantic:
            ix_emb=fields.pop()
            assert ix_emb.min(initial=0)>=-1 and ix_emb.max(initial=0)<len(code)-1
            topic=code[ix_emb].astype('i4')
            topic=np.where((fields[1]>=0)&(topic>=0),fields[1]*4096+topic,-1).astype('i4')
        else:
            topic=fields[0]  # Valid buffer, unused for exact comparisons.
        call(2 if semantic else int(escalation),len(d),len(lookup),len(terms),len(term),lookup,off,*fields,topic,k[good].astype('i4'),bank[ix],co,order,feed,ho,history,im,qm)
        total+=len(d);events+=int(off[-1])
        if (j+1)%64==0:print(split,j+1,total,flush=True)
    assert total==len(keys)
    assert np.array_equal(im[:,0,:,:2],im[:,1,:,:2])
    assert (im[:,:,:,3:]<=im[:,:,:,2,None]).all() and (qm[:,:,:,1:]<=qm[:,:,:,0,None]).all()
    np.save(dest/'item.npy',im);np.save(dest/'query.npy',qm)
    report=dict(split=split,known_full=len(full),known_lag=len(early),snapshots=total,historical_slots=events,
                full_end=int(full['timestamp'].max()),lag_end=int(early['timestamp'].max()),
                query_start=int(query['timestamp'].min()),unique_terms=len(terms),query_rows=len(term),
                item_totals=im.sum(axis=2,dtype='i8').tolist(),query_totals=qm.sum(axis=2,dtype='i8').tolist())
    (HERE/(prefix+split+'-inventory.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split',choices=['val','test'])
    cli.add_argument('--action',action='store_true');cli.add_argument('--semantic',action='store_true')
    args=cli.parse_args();collect(args.split,args.action or args.semantic,args.semantic)
