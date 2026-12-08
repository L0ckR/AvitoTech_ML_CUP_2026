"""Observe a chosen and a passed exposure of the same listing from distinct earlier buyers."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..shared_assortment.stage import FILES
from ..exact_covisits.release.features import TEST,VAL
from ..market.graph import RAW_TRAIN,embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-conditional-audience')
CUT=1789603200
def index():
    WORK.mkdir(exist_ok=True)
    known=pl.concat([pl.scan_parquet(str(k/'*.parquet')).select('user_id') for k in (VAL,TEST)]).unique().collect()['user_id']
    rows=(pl.scan_parquet(FILES).select('feed_id','user_id','timestamp').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(known.implode())).collect()
          .sort('timestamp','feed_id').unique('user_id',keep='first',maintain_order=True).sort('feed_id').with_row_index('doc'))
    (WORK/'parts').mkdir(exist_ok=True)
    rows.write_parquet(WORK/'roster.parquet');keys=rows['feed_id'].to_numpy()
    u=np.lib.format.open_memmap(WORK/'buyers.npy',mode='w+',dtype='i1',shape=(len(rows),128))
    count=0
    for j,path in enumerate(FILES):
        x=pl.read_parquet(path,columns=['feed_id','user_embedding','item_id','category_id','item_id__embedding_idx','target','pos'])
        ids=x['feed_id'].to_numpy();idx=np.searchsorted(keys,ids);keep=keys[idx.clip(max=len(keys)-1)]==ids
        d=x.with_columns(pl.Series('doc',idx.astype('i4'))).filter(pl.Series(keep))
        if not len(d):continue
        doc=d['doc'].to_numpy();u[doc]=d['user_embedding'].explode().to_numpy().reshape(-1,128);count+=len(d)
        # Both members of any contrast precede a separate observed action in the same slate.
        events=d.select('doc','item_id','category_id','item_id__embedding_idx','target','pos').explode('item_id','category_id','item_id__embedding_idx','target','pos')
        eligible=(events.with_columns(pl.col('pos').filter(pl.col('target')>0).max().over('doc').alias('last'))
            .filter((pl.col('item_id')>0)&(pl.col('item_id__embedding_idx')>=0)&(pl.col('pos')<pl.col('last'))&(pl.col('pos')<64))
            .unique(['doc','item_id'],keep='first',maintain_order=True).drop('last'))
        eligible.write_parquet(WORK/'parts'/f'{j:04}.parquet')
        if (j+1)%128==0: print('indexed',j+1,flush=True)
    assert count==len(rows)
def pairs():
    ro=pl.read_parquet(WORK/'roster.parquet');ts=ro['timestamp'].to_numpy()
    x=pl.scan_parquet(str(WORK/'parts/*.parquet'))
    out=[];stats={}
    # Hash partitions keep the working set bounded. All impressions for the same ID stay together.
    for phase,selection in [('early',pl.col('timestamp')<CUT),('late',pl.col('timestamp')>=CUT)]:
        count={}
        for chunk in range(8):
            d=(x.filter(pl.col('item_id')%8==chunk).join(ro.lazy().select('doc','timestamp'),on='doc').filter(selection)
               .with_columns((pl.col('timestamp')//172800).alias('period'),(pl.col('pos')//3).alias('slot'))
               .select('item_id','category_id','period','slot','pos','item_id__embedding_idx','doc','target','timestamp').collect())
            key=['item_id','category_id','period','slot']
            def subset(label,name):
                # Independent of outcome within each side, avoids reusing the very same exposure in many pairs.
                ds=(d.filter(pl.col('target')==label).sort(*key,pl.col('doc').hash(seed=493145)).with_columns(
                      pl.int_range(pl.len()).over(key).cast(pl.UInt32).alias('occ')))
                return ds.select(*key,'occ',pl.col('doc').alias(name),pl.col('pos').alias(name+'_pos'),pl.col('timestamp').alias(name+'_t'),
                                 *([pl.col('item_id__embedding_idx').alias('ix')] if label else []))
            a,b=subset(1,'positive'),subset(0,'negative')
            paired=a.join(b,on=[*key,'occ'],validate='1:1').select('item_id','category_id','ix','positive','negative','positive_pos','negative_pos','positive_t','negative_t')
            assert (paired['positive']!=paired['negative']).all() and (paired['positive_pos']-paired['negative_pos']).abs().max()<=2
            out.append(paired.with_columns(pl.lit(phase).alias('split')))
            count[chunk]=[len(d),len(a),len(paired)]
        stats[phase]=np.sum(list(count.values()),axis=0).tolist()
        print(phase,stats[phase],flush=True)
    frame=pl.concat(out).sort('split','item_id','positive')
    frame.write_parquet(WORK/'pairs.parquet')
    result=dict(roster=len(ro),source_rows_positive_pairs=stats,unique_paired_items=frame['item_id'].n_unique(),last_timestamp=int(ts.max()),seed=493145)
    (HERE/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':index();pairs()
