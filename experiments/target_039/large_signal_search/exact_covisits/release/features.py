"""Extract leave-current-buyer-out exact co-visits from complete donor histories."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import SHARED,KEY,ID,HIST,WORK as ORIGINAL
from ..evaluate import COLS
from ...choice_expert.evaluate import RAW as VAL
from experiments.target_039.learner.fit import TEMPLATE
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
TEST=TEMPLATE.parent/'impressions'
EDGES=Path('/tmp/avito-cross-category-audience/edges.bin')
OUT={'test':Path('/tmp/avito-exact-test'),'val':Path('/tmp/avito-exact-validation-replay')}


def atomic(path,values):
    temp=path.with_suffix('.partial.npy')
    np.save(temp,values);temp.replace(path)


def raw(root):
    df=pl.read_parquet(str(root/'*.parquet'),columns=[KEY,'user_id','timestamp',ID,HIST]).sort(KEY)
    assert df[KEY].n_unique()==len(df)
    # Same sort as official prediction alignment. Deduplicate repeated historical interactions, keep zero-ID lists empty.
    df=df.with_columns(pl.col(ID).list.sort(),pl.col(HIST).list.eval(pl.element().filter(pl.element()>0)).list.unique().list.sort())
    n=df[ID].list.len().to_numpy().astype('i8');h=df[HIST].list.len().to_numpy().astype('i8')
    c=df[ID].explode().drop_nulls().cast(pl.Int32).to_numpy()
    hist=df[HIST].explode().drop_nulls().cast(pl.Int32).to_numpy()
    assert len(c)==n.sum() and len(hist)==h.sum()
    return df.select(KEY,'user_id','timestamp'),c,hist,n,h


def index(path,term):
    # Store a CSR on every raw item from the test history OR from the test candidate roster.
    # Raw graph builders deduplicate documents by real buyer ID and item ID exactly.
    atomic(path/'terms.npy',term)
    ed=np.memmap(EDGES,dtype='<i4',mode='r').reshape(-1,2)
    assert len(ed)==248245469
    # Direct lookup is faster than 248 million binary searches. Larger raw IDs map to zero (no query term).
    counts=np.load(EDGES.parent/'counts.npy',mmap_mode='r')
    tab=np.zeros(max(len(counts),1+int(term[-1])),'i4')
    tab[term]=np.arange(1,len(term)+1,dtype='i4')
    exp=int(counts[term[term<len(counts)]].sum(dtype='i8'))
    packed=np.empty(exp,'u8');off=0
    for st in range(0,len(ed),2**21):
        chunk=ed[st:st+2**21]
        ids=tab[chunk[:,1]]
        keep=ids>0;take=int(keep.sum())
        packed[off:off+take]=((ids[keep].astype('u8')-1)<<32)|chunk[keep,0].astype('u8')
        off+=take
    assert off==exp;del tab
    packed.sort(kind='quicksort')
    for a in range(1,len(packed),2**22):
        b=min(a+2**22,len(packed));assert np.all(packed[a:b]>packed[a-1:b-1])
    degrees=np.zeros(len(term),'i8');hit=term<len(counts);degrees[hit]=counts[term[hit]]
    offsets=np.r_[0,np.cumsum(degrees,dtype='i8')]
    assert int(offsets[-1])==len(packed)
    docs=(packed&np.uint64(0xffffffff)).astype('i4')
    assert np.array_equal((packed[offsets[:-1][degrees>0]]>>32),np.flatnonzero(degrees))
    atomic(path/'indptr.npy',offsets);atomic(path/'docs.npy',docs)
    return exp


def run(split):
    now=time.monotonic();path=OUT[split];path.mkdir(exist_ok=True)
    roster,c,h,n,nh=raw(TEST if split=='test' else VAL)
    terms=np.unique(np.r_[c[c>0],h]);terms=terms.astype('i4')
    donors=pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    uid=donors['user_id'].to_numpy().astype('i4');ts=donors['timestamp'].to_numpy().astype('i4')
    assert uid.min()>0 and len(uid)==len(np.unique(uid)) and np.array_equal(donors['doc'].to_numpy(),np.arange(len(uid)))
    assert ts.max()<roster['timestamp'].min()
    atomic(path/'doc_uid.npy',uid);atomic(path/'doc_ts.npy',ts)
    edges=index(path,terms)
    print(split,'CSR READY',len(terms),edges,'seconds',time.monotonic()-now,flush=True)
    # Linux-native code reads the data section after NumPy's header. Save simple query arrays in a single form.
    def map_id(x):
        positions=np.searchsorted(terms,x)
        ok=(x>0)&(positions<len(terms))&(terms[positions.clip(max=len(terms)-1)]==x)
        assert np.all(ok==(x>0))
        return np.where(ok,positions,-1).astype('i4')
    blocked=(roster.join(donors.select('user_id','doc'),on='user_id',how='left',validate='m:1',maintain_order='left')
             .select(pl.col('doc').cast(pl.Int32).fill_null(-1)).to_series().to_numpy())
    atomic(path/'excluded_doc.npy',blocked)
    for name,val in [('query_item',map_id(c)),('history',map_id(h)),('query_off',np.r_[0,n.cumsum()].astype('i8')),
                     ('hist_off',np.r_[0,nh.cumsum()].astype('i8'))]:
        atomic(path/(name+'.npy'),val)
    tif=path/'search-exact'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'witness.cpp'),'-o',str(tif)],check=True)
    subprocess.run([str(tif),str(path),str(len(donors))],check=True)
    flags=np.fromfile(path/'flags.bin',dtype='u1').reshape(-1,2)
    assert len(flags)==len(c) and np.all(flags[:,0]<=flags[:,1]) and flags.max()<=1
    assert not np.any((flags[:,0]!=flags[:,1])&np.repeat(blocked<0,n))
    feat=pl.DataFrame({KEY:np.repeat(roster[KEY].to_numpy(),n),ID:c,'any_witness':flags[:,0].astype(bool)})
    assert not feat.select(KEY,ID).is_duplicated().any()
    file=path/'witness.parquet';temp=file.with_suffix('.partial');feat.write_parquet(temp,compression='zstd');temp.replace(file)
    eligible=blocked>=0;loss=flags[:,1]>flags[:,0]
    stats={'feeds':len(n),'candidate_rows':len(c),'history_distinct_rows_across_buyers':len(h),'terms':len(terms),'doc_count':len(uid),
           'retained_edges':edges,'min_query_time':roster['timestamp'].min(),'max_donor_time':int(ts.max()),
           'feeds_with_donor_own_buyer':int(eligible.sum()),'candidates_in_overlapping_buyer_feeds':int(n[eligible].sum()),
           'supported':int(flags[:,0].sum()),'supported_feeds':int(np.maximum.reduceat(flags[:,0],np.r_[0,n.cumsum()[:-1]]).sum()),
           'self_removal_lost_candidates':int(loss.sum()),'self_removal_affected_feeds':int(np.maximum.reduceat(loss,np.r_[0,n.cumsum()[:-1]]).sum()),
           'witness_parquet_sha256':digest(file),'raw_248m_edges_sha256':digest(EDGES)}
    if split=='val':
        keys=pl.read_parquet(SHARED/'query.parquet',columns=[KEY,ID,'wave'])
        original=np.memmap(ORIGINAL/'scores.bin','f4',mode='r').reshape(-1,2,len(COLS))
        idx=(keys['wave']=='v').to_numpy()
        assert keys.filter(idx).select(KEY,ID).cast(feat.select(KEY,ID).schema).equals(feat.select(KEY,ID))
        delta=(flags[:,0]>0)!=(original[idx,0,1]>0)
        assert not delta.any()
        stats['independent_validation_mismatches_all_rows']=int(delta.sum())
    else:
        sample=pl.read_parquet(TEMPLATE,columns=[KEY,ID]).sort(KEY,ID)
        assert sample.cast(feat.select(KEY,ID).schema).equals(feat.select(KEY,ID))
    (HERE/(split+'-features.json')).write_text(json.dumps(stats,indent=2)+'\n')
    print(split,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=OUT);run(p.parse_args().split)
