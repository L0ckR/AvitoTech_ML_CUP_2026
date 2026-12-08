"""Independently replay original Parquet records for a fixed random sample of matched assignments."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .bank import ROOT,WORK,DT,save



def main():
    rng=np.random.default_rng(643897)
    raw=np.memmap(WORK/'grouped.bin',dtype=DT,mode='r')
    ids=np.load(WORK/'ids.npy');docs=np.load(WORK/'docs.npz')
    v=np.load(WORK/'matches.npz');take=rng.choice(len(v['case']),48,replace=False)
    subset=raw[np.column_stack([v['case'][take],v['control'][take]]).ravel()]
    feeds=docs['feed'][subset['doc']];item=ids[subset['item']]
    tabs={}
    for k in range(512):
        folder=ROOT/'train'/f'{k:03d}';f=np.load(folder/'feed.npy',mmap_mode='r')
        j=np.flatnonzero(np.isin(f,feeds))
        if len(j):tabs[k]=f[j].copy()
    names=['feed_id','user_id','timestamp','item_id','category_id','target','pos',*[f'f{k}' for k in range(1,6)]]
    manifest=json.loads(Path('/tmp/avito-prospective-choices/inventory.json').read_text())
    paths={int(k.split('-')[1]):v for k,v in manifest.items()}
    assert len(paths)==512
    store={}
    for k,vv in tabs.items():
        f=pl.scan_parquet(paths[k]).select(names).filter(pl.col('feed_id').is_in(pl.Series(vv).implode())).collect()
        for rec in f.iter_rows(named=True):store[rec['feed_id']]=rec
    err=0
    for j,r in enumerate(subset):
        rec=store[int(feeds[j])];iid=int(item[j]);pos=np.asarray(rec['pos'])
        match=np.flatnonzero((np.asarray(rec['item_id'])==iid)&(pos==r['pos']))
        assert len(match)==1
        k=match[0];expected=np.asarray([rec[f'f{x}'][k] for x in range(1,6)],'f4')
        err=max(err,float(abs(expected-r['x']).max()))
        assert rec['target'][k]==r['target'] and rec['category_id'][k]==r['cat'] and len(pos)==r['size']
        assert rec['timestamp']==docs['time'][r['doc']] and rec['user_id']==docs['uid'][r['doc']]
        assert 0<pos[k]<pos.max() and (pos.max()>=30 or pos[k]!=pos.max()-2)
        if r['target']==0:assert pos[np.asarray(rec['target'])>0].max()>pos[k]
    assert err==0
    save('audit',dict(sample_pairs=len(take),raw_rows=len(subset),raw_impression_shards=len(tabs),distinct_feeds=len(store),
                      original_numeric_max_error=err,verified_target_category_position_reached_rule_and_user=True))


if __name__=='__main__':main()
