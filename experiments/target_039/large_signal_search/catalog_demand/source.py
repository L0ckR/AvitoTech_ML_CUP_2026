"""Recover earlier buyer-item source demand and comparable inventory across complete earlier snapshots."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..market.graph import ROSTER,RAW_VAL

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-catalog-demand')
CUT=1789344000 # Sep 14 UTC, date of observed snapshot, not per-event times
H=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
C=['item_id','item_id__embedding_idx','category_id','pos','target','f4','f5']
SUMS=['hist','type1','actual','permuted','matched_type','matched_actual','matched_permuted','shows','expected_type','expected_actual']
INVENTORY=Path('/tmp/avito-expand120-20261120/raw-inventory.json')
CELLS=64*12*8*6*3*3


def prepare(files):
    cols=['feed_id','timestamp','user_id']
    source=pl.scan_parquet(files).select(cols).collect()
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('timestamp','user_id').collect()
    assert source['timestamp'].max()<val['timestamp'].min()
    known=val['user_id'].filter(val['user_id']>0).unique()
    use=(source.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(known.implode()))
         .sort('user_id','timestamp','feed_id').unique('user_id',keep='first',maintain_order=True))
    assert use['user_id'].n_unique()==len(use)
    return use


def exp_rows(df):
    return (df.select('feed_id','user_id','timestamp',*C).with_columns(pl.col('item_id').list.len().alias('n'),pl.col('pos').list.max().alias('last'))
            .explode(C).filter(pl.col('item_id')>0))


def code(d):
    c=d['category_id'].to_numpy().astype(int); p=d['pos'].to_numpy().astype(int)
    pos=np.digitize(p,[1,2,4,6,9,15,24,36,60,90,150]);end=np.digitize(d['last'].to_numpy().astype(int)-p,[1,2,3,5,12,28,60])
    n=np.digitize(d['n'].to_numpy(),[16,32,60,100,180])
    q4=(d['f4'].to_numpy()*3).astype(int).clip(0,2);q5=(d['f5'].to_numpy()*3).astype(int).clip(0,2)
    return ((((c*12+pos)*8+end)*6+n)*3+q4)*3+q5


def propensity(files,use):
    path=WORK/'propensity.npy'
    if path.exists():return np.load(path)
    ids=use.filter(pl.col('timestamp')<CUT)['feed_id']
    count=np.zeros((2,CELLS),np.float64);target=np.zeros_like(count)
    for p in files:
        r=exp_rows(pl.scan_parquet(p).filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id','user_id','timestamp',*C).collect())
        ix=code(r)
        for fold in [0,1]:
            m=r['user_id'].to_numpy()%2==fold
            count[fold]+=np.bincount(ix[m],minlength=CELLS)
            target[fold]+=np.bincount(ix[m],weights=r['target'].to_numpy()[m],minlength=CELLS)
    # Smooth to coarser category-position-end cells, preserving the end-of-slate selection feature.
    co=count.reshape(2,-1,54).sum(2);ct=target.reshape(2,-1,54).sum(2)
    coarse=(ct+200*target.sum(1)[:,None]/count.sum(1)[:,None])/(co+200)
    rate=(target+100*np.repeat(coarse,54,axis=1))/(count+100)
    np.save(path,rate)
    return rate


def extract(df,rate,rng):
    meta=['feed_id','user_id','timestamp']
    evt=(df.select(*meta,*H).explode(H).filter(pl.col(H[0])>0)
         .with_columns(((pl.col('feed_id').cum_count().over('feed_id')-1)//32).clip(0,4).alias('age')))
    slim=evt.select('feed_id','timestamp',pl.col(H[0]).alias('id'),pl.col(H[1]).alias('ix'),pl.col(H[2]).alias('cat'))
    allh=(slim.unique(['feed_id','id'],keep='first',maintain_order=True)
          .with_columns((pl.col('timestamp')>=CUT).cast(pl.Int8).alias('period')).group_by('period','id').agg(
            pl.len().alias('hist'),pl.col('ix').max(),pl.col('cat').first()))
    h=(evt.filter(pl.col(H[3])==1).unique(['feed_id',H[0]],keep='first',maintain_order=True)
       .select('feed_id','timestamp','age',pl.col(H[0]).alias('id'),pl.col(H[2]).alias('cat'),(pl.col(H[4])==1).cast(pl.Int32).alias('actual')))
    sortkey=((h['feed_id'].to_numpy().astype(np.int64)*128+h['cat'].to_numpy())*8+h['age'].to_numpy())
    sorted_=np.argsort(sortkey,kind='stable'); perm=np.lexsort((rng.random(len(h)),sortkey)); y=h['actual'].to_numpy()
    null=np.empty(len(h),np.int32);null[sorted_]=y[perm]
    h=h.with_columns(pl.Series('permuted',null),(pl.col('timestamp')>=CUT).cast(pl.Int8).alias('period'))
    d=exp_rows(df)
    # Exposures are later than the history *within* each snapshot and before any official evaluation.
    # They represent available inventory, not assumed historical opportunities for a particular event.
    prob=rate[1-(d['user_id'].to_numpy()%2),code(d)]
    d=d.rename({'item_id':'id','item_id__embedding_idx':'ix','category_id':'cat'}).with_columns(pl.Series('base',prob),
            (pl.col('timestamp')>=CUT).cast(pl.Int8).alias('period'))
    fs=['feed_id','cat'];strata=d.select(fs).unique()
    hm=h.join(strata,on=fs,how='semi')
    full=h.group_by('period','id').agg(pl.len().alias('type1'),pl.col('actual','permuted').sum())
    matched=hm.group_by('period','id').agg(pl.len().alias('matched_type'),pl.col('actual').sum().alias('matched_actual'),
                                            pl.col('permuted').sum().alias('matched_permuted'))
    vol=hm.group_by(fs).agg(pl.len().alias('nt'),pl.col('actual').sum().alias('ny'),pl.col('permuted').sum().alias('nswap'))
    assert vol['ny'].equals(vol['nswap'])
    w=(d.join(vol.select(*fs,'nt','ny'),on=fs,how='left')
       .with_columns((pl.col('base')/pl.col('base').sum().over(fs)).alias('frac')).group_by('period','id')
       .agg(pl.col('feed_id').n_unique().alias('shows'),(pl.col('frac')*pl.col('nt').fill_null(0)).sum().cast(pl.Float32).alias('expected_type'),
        (pl.col('frac')*pl.col('ny').fill_null(0)).sum().cast(pl.Float32).alias('expected_actual'),pl.col('ix').max(),pl.col('cat').first()))
    groups=['period','id']
    idx=pl.concat([allh.select(*groups,'cat','ix'),w.select(*groups,'cat','ix')]).group_by(groups).agg(pl.col('cat').first(),pl.col('ix').max())
    for frame in [allh.select(*groups,'hist'),full,matched,w.select(*groups,'shows','expected_type','expected_actual')]:
        idx=idx.join(frame,on=groups,how='left')
    idx=idx.with_columns(pl.col(SUMS).fill_null(0))
    np.testing.assert_allclose(idx['expected_type'].sum(),len(hm),rtol=1e-5)
    np.testing.assert_allclose(idx['expected_actual'].sum(),hm['actual'].sum(),rtol=1e-5)
    return idx,{'source_snapshots':len(df),'distinct_user_item_type1':len(h),'distinct_user_item_origin11':int(y.sum()),
                'within_buyer_permuted_origin_codes_changed':int((y!=null).sum()),'matched_inventory_origin':int(hm['actual'].sum())}


def assemble(files):
    # The inverse mapping occupies one int32 per catalogue ID; the actual statistics are stored in compact ID order.
    keep=pl.scan_parquet(files).select('id').unique().sort('id').collect()['id'].to_numpy()
    remap=np.full(int(keep.max())+1,-1,np.int32);remap[keep]=np.arange(len(keep),dtype=np.int32)
    out={k:np.zeros((2,len(keep)),dtype=np.float32 if k.startswith('expected') else np.int32) for k in SUMS}
    cat=np.full(len(keep),-1,np.int8);idx=np.full(len(keep),-1,np.int32)
    for p in files:
        d=pl.read_parquet(p);i=remap[d['id'].to_numpy()];t=d['period'].to_numpy()
        cat[i]=d['cat'].to_numpy();np.maximum.at(idx,i,d['ix'].to_numpy())
        # The key (period,item) is unique within a shard.
        for k in SUMS:out[k][t,i]+=d[k].to_numpy()
    for k,v in {**out,'id':keep,'ix':idx,'cat':cat}.items():np.save(WORK/f'{k}.npy',v)
    print('Compact complete catalogue',len(keep),flush=True)
    return len(keep)


def main():
    WORK.mkdir(exist_ok=True);folder=WORK/'partials';folder.mkdir(exist_ok=True)
    raw=sorted(json.loads(ROSTER.read_text()).values(),key=lambda p:Path(p).name)
    use=prepare(raw);ids=use['feed_id'];prob=propensity(raw,use)
    report={'known_buyers':len(use),'shards':len(raw),'official_val_buyers_excluded':True,'counters':{}}
    for j,p in enumerate(raw):
        dst=folder/f'{j:03d}.parquet';stat=folder/f'{j:03d}.json'
        if not dst.exists() or not stat.exists():
            frame=pl.scan_parquet(p).filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id','user_id','timestamp',*C,*H).collect()
            _,v=extract(frame,prob,np.random.default_rng(394951+j))
            _.write_parquet(dst);stat.write_text(json.dumps(v))
        vals=json.loads(stat.read_text())
        for k,v in vals.items():report['counters'][k]=report['counters'].get(k,0)+v
        if (j+1)%32==0: print('Source shards',j+1,flush=True)
    report['catalogue_items']=assemble(sorted(folder.glob('*.parquet')))
    (HERE/'source.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
