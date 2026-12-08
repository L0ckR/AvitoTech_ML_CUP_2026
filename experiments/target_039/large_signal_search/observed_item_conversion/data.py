"""Audience statistics from latest earlier snapshots; no validation targets in the collector."""
import ctypes as ct
import json
import subprocess
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.data import FILES,KEY,ID,HIST,KIND,SOURCE
from ..exact_covisits.release.features import VAL,atomic
from ..exact_covisits.recent.data import HERE as RECENT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observed-item-conversion')
CAT='history__category_id'
NAMES=['buyers','buyers_with_low','low_events','eligible','later_events','conversion','permuted','higher_any','mutable_conversions','mutable_permuted']


def last(meta):
    return (meta.sort('user_id','timestamp',KEY,descending=[False,True,False])
            .unique('user_id',keep='first',maintain_order=True).sort(KEY))


def fold(uid):
    x=uid.astype('u4')+np.uint32(173781)
    x^=x>>16;x*=np.uint32(0x7feb352d);x^=x>>15;x*=np.uint32(0x846ca68b);x^=x>>16
    return (x%100>=70).astype('i4')


def main():
    WORK.mkdir(exist_ok=True)
    v=pl.scan_parquet(str(VAL/'*.parquet')).select(KEY,ID,'category_id','user_id','timestamp').collect()
    ids=v.filter(pl.col('user_id')>0)['user_id'].unique()
    item_cat=v.select(ID,'category_id').explode(ID,'category_id').unique().filter(pl.col(ID)>0)
    # Listing categories are stable in the vast majority; define the modal category on published candidate rows.
    cats=(v.select(ID,'category_id').explode(ID,'category_id').filter(pl.col(ID)>0).group_by(ID,'category_id')
          .len().sort(ID,'len','category_id',descending=[False,True,False]).unique(ID,keep='first',maintain_order=True))
    terms=cats[ID].to_numpy().astype('i4');cat=cats['category_id'].to_numpy().astype('i4')
    assert np.all(np.diff(terms)>0)
    atomic(WORK/'terms.npy',terms);atomic(WORK/'category.npy',cat)
    cutoff=int(json.loads((RECENT/'lag.json').read_text())['bank']['recent']['last_snapshot'])
    meta=(pl.scan_parquet(FILES).select(KEY,'timestamp','user_id').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(ids.implode())).collect())
    full=last(meta);lag=last(meta.filter(pl.col('timestamp')<=cutoff))
    assert full['timestamp'].max()<v['timestamp'].min() and lag['timestamp'].max()==cutoff
    shapes=pl.concat([full.with_columns(pl.lit(1).alias('flags')),lag.with_columns(pl.lit(2).alias('flags')),
                     full.filter(pl.col('timestamp')>cutoff).with_columns(pl.lit(4).alias('flags'))])
    combined=shapes.group_by(KEY,'user_id','timestamp').agg(pl.col('flags').sum()).sort(KEY)
    keys=combined[KEY].to_numpy();flags=combined['flags'].to_numpy().astype('i4');folds=fold(combined['user_id'].to_numpy())
    counts=np.zeros((3,2,len(terms),len(NAMES)),'i4');total=np.zeros((3,2,15),'i8');lookup=np.full(terms[-1]+1,-1,'i4');lookup[terms]=np.arange(len(terms),dtype='i4')
    lib=WORK/'collect.so'
    subprocess.run(['g++','-O3','-shared','-fPIC','-std=c++17',str(HERE/'collect.cpp'),'-o',str(lib)],check=True)
    run=ct.CDLL(str(lib)).collect
    integral=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS')
    long=np.ctypeslib.ndpointer(dtype='i8',flags='C_CONTIGUOUS')
    run.argtypes=[ct.c_int]*3+[integral]*10+[long]
    booked=0
    for j,path in enumerate(FILES):
        frame=pl.read_parquet(path,columns=[KEY,HIST,CAT,KIND,SOURCE]);fk=frame[KEY].to_numpy()
        ix=np.searchsorted(keys,fk);ok=(ix<len(keys))&(keys[ix.clip(max=len(keys)-1)]==fk)
        ff=frame.filter(pl.Series(ok));ix=ix[ok];ins=ff[KEY].to_numpy().astype('i4')
        sizes=ff[HIST].list.len().fill_null(0).to_numpy().astype('i4')
        off=np.r_[np.zeros(1,'i4'),np.cumsum(sizes,dtype='i4')]
        arrays=[np.ascontiguousarray(ff[k].explode(empty_as_null=False,keep_nulls=False).fill_null(-1).to_numpy(),dtype='i4') for k in (HIST,CAT,KIND,SOURCE)]
        assert all(len(a)==off[-1] for a in arrays)
        assert run(len(ff),len(terms),len(lookup),lookup,off,*arrays,flags[ix],folds[ix],ins,counts,total)==0
        booked+=len(ff)
        if (j+1)%64==0: print('shards',j+1,'profiles',booked,flush=True)
    assert booked==len(keys) and np.array_equal(total[:,:,7],total[:,:,8])
    atomic(WORK/'counts.npy',counts)
    cnts=['known_buyers','history_events',*NAMES,'changed_placebo_labels','mutable_exposures','item_matches_val']
    receipt={'cutoff':cutoff,'last_source_time':full['timestamp'].max(),'first_validation_time':v['timestamp'].min(),
             'unique_validation_candidates':len(terms),'validation_known_users_excluded':len(ids),'known_source_buyers':len(full),'lag_buyers':len(lag),
             'item_ids_with_multiple_candidate_category':len(item_cat)-len(cats),'count_fields':NAMES,'all_catalogue':{},'validation_item_catalogue':{}}
    for j,p in enumerate(['full','lag','postlag']):
        receipt['all_catalogue'][p]={c:int(m) for c,m in zip(cnts,total[j].sum(0))}
        receipt['validation_item_catalogue'][p]={c:int(m) for c,m in zip(NAMES,counts[j].sum(axis=(0,1),dtype='i8'))}
    (HERE/'source.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt['all_catalogue']['full'],flush=True)


if __name__=='__main__':main()
