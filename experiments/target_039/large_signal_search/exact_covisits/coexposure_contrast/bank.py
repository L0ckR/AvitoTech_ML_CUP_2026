"""Two distinct, exact term→buyer posting lists from one protected snapshot per buyer."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ...sequential_transducer.data import ROOT as STAGE
from ...sequential_transducer.stage import inventory

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-exact-coexposure-contrast')
QUERY = Path('/tmp/avito-exact-validation-replay')


def save(key, value):
    tmp=WORK/(key+'.partial.npy'); np.save(tmp,value); tmp.replace(WORK/(key+'.npy'))


def read(key):
    return np.load(WORK/(key+'.npy'),mmap_mode='r')


def query(key):
    return np.load(QUERY/(key+'.npy'),mmap_mode='r')


def document_roster(paths):
    meta = {k: np.concatenate([np.load(p/(k+'.npy')) for p in paths]) for k in ('feed','uid','timestamp')}
    f,u,t = (meta[k] for k in ('feed','uid','timestamp'))
    banned=np.unique(np.concatenate([np.load(p) for split in ('val','test') for p in (STAGE/split).glob('*/uid.npy')]))
    banned=banned[banned>0]; assert len(banned)==40956
    keep=np.flatnonzero((u>0) & ~np.isin(u,banned))
    perm=keep[np.lexsort((f[keep],-t[keep].astype('i8'),u[keep]))]
    latest=perm[np.r_[True,np.diff(u[perm])!=0]]
    assert np.all(np.diff(u[latest])>0)
    doc = np.full(f.max()+1,-1,'i4'); doc[f[latest]]=np.arange(len(latest),dtype='i4')
    for k in meta: save('source-'+k,meta[k][latest])
    return doc,dict(source_feeds=len(f),source_unique_buyers=len(latest),min_donor_time=int(t[latest].min()),
                    max_donor_time=int(t[latest].max()), excluded_val_test_people=len(banned), donors_buyer_overlap=0)


def main():
    WORK.mkdir(exist_ok=True)
    paths=sorted((STAGE/'train').glob('[0-9][0-9][0-9]')); assert len(paths)==512
    files=inventory('train'); donors,stats=document_roster(paths)
    terms=query('terms'); lookup=np.full(max(112_000_000,int(terms.max())+1),-1,'i4'); lookup[terms]=np.arange(len(terms),dtype='i4')
    cats=np.zeros(len(terms),'i1'); totals={k:0 for k in ('demand','shown')}; slices={k:[] for k in totals}
    official=pl.scan_parquet('/tmp/avito-model-plan/real_val/impressions/*.parquet').select(pl.col('timestamp').min()).collect().item(); assert stats['max_donor_time']<official
    stats['min_validation_time']=int(official)
    for part,path in enumerate(paths):
        feed=np.load(path/'feed.npy'); doc=donors[feed]; keep=doc>=0
        raw=pl.read_parquet(files[part],columns=['feed_id','history__item_id','history__category_id'])
        assert np.array_equal(raw['feed_id'].to_numpy(),feed)
        for mode in totals:
            if mode=='shown':
                item=np.load(path/'iid.npy'); cat=np.load(path/'cat.npy'); group=np.repeat(doc,np.load(path/'size.npy'))
            else:
                h=raw.filter(pl.Series(keep)); sizes=h['history__item_id'].list.len().to_numpy()
                item=h['history__item_id'].explode().drop_nulls().to_numpy(); cat=h['history__category_id'].explode().drop_nulls().to_numpy(); group=np.repeat(doc[keep],sizes)
            assert len(item)==len(cat)==len(group)
            ids=lookup[item]; good=(ids>=0)&(group>=0); ids=ids[good]; cats[ids]=cat[good]
            packed=(ids.astype('u8')<<32)|group[good].astype('u8'); packed=np.unique(packed)
            totals[mode]+=len(packed); slices[mode].append(packed)
        if (part+1)%64==0: print('indexed',part+1,totals,flush=True)
    for mode in totals:
        edges=np.concatenate(slices.pop(mode)); edges.sort()
        assert np.all(edges[1:]>edges[:-1]); terms_per_doc=(edges>>32).astype('i4')
        sizes=np.bincount(terms_per_doc,minlength=len(terms));save(mode+'-ptr',np.r_[0,sizes.cumsum(dtype='i8')]);save(mode+'-doc',edges.astype('i4'))
        del edges,terms_per_doc
    save('category',cats)
    stats.update(source_edges=totals,terms=len(terms),source_shards=len(paths),method='latest available snapshot per known source buyer; smallest feed_id for rounded timestamp ties; full historical distinct IDs and full displayed distinct IDs from that same impression; both official buyer sets excluded')
    report=json.dumps(stats,indent=2)+'\n';(HERE/'bank.json').write_text(report); tmp=WORK/'bank.partial.json';tmp.write_text(report);tmp.replace(WORK/'bank.json');print(stats,flush=True)

if __name__=='__main__':main()
