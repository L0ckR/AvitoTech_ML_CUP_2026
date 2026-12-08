import json
from pathlib import Path
import numpy as np
import polars as pl
from ..conditional_audience.data import WORK as ARCH,CUT
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-choice-audience-density');WORK.mkdir(exist_ok=True)
def gather():
    pairs=pl.read_parquet(ARCH/'pairs.parquet')
    ro=pl.read_parquet(ARCH/'roster.parquet')
    assert ro['user_id'].n_unique()==len(ro)
    tags=ro['user_id'].hash(seed=619326).to_numpy()%4
    assert np.array_equal(ro['doc'].to_numpy(),np.arange(len(ro)))
    audit={}
    for phase,old in [('early',True),('late',False)]:
        d=pairs.filter(pl.col('split')==phase)
        allowed=(tags[d['positive'].to_numpy()]!=0)&(tags[d['negative'].to_numpy()]!=0)
        bank=(d.filter(pl.Series(allowed)).with_columns(pl.max_horizontal('positive_t','negative_t').alias('available'))
               .sort('item_id','available','positive','negative').unique('item_id',keep='first',maintain_order=True)
               .sort('item_id').with_row_index('w').select('w','item_id','category_id','ix','positive','negative','available'))
        views=ro.filter(pl.Series((tags==0)&((ro['timestamp'].to_numpy()<CUT)==old))).select('doc','timestamp')
        # Join each historical evidence only to a strictly later offered menu.
        ea=(pl.scan_parquet(str(ARCH/'parts/*.parquet')).select('doc','item_id','category_id')
            .join(views.lazy(),on='doc').join(bank.lazy().select('item_id','category_id','w','available'),on=['item_id','category_id'])
            .filter(pl.col('timestamp')>pl.col('available')).select('doc','category_id','w').collect())
        arr=(ea.with_columns(pl.struct('doc','w').hash(seed=14353).alias('hash')).sort('doc','category_id','hash')
            .group_by('doc','category_id').head(6).select('doc','category_id','w'))
        z=(arr.join(arr,on=['doc','category_id'],suffix='_b').filter(pl.col('w')<pl.col('w_b')).select('doc','w','w_b').sort('doc','w','w_b'))
        a,b=z['w'].to_numpy(),z['w_b'].to_numpy()
        p,n=bank['positive'].to_numpy(),bank['negative'].to_numpy()
        ok=(p[a]!=p[b])&(p[a]!=n[b])&(n[a]!=p[b])&(n[a]!=n[b])
        z=z.filter(pl.Series(ok))
        assert not np.any(tags[p]==0) and not np.any(tags[n]==0)
        audit[phase]=dict(source_items=len(bank),anchor_pool=len(views),eligible_rows=len(ea),four_witness_edges=len(z),
                          anchor_menus=z['doc'].n_unique(),distinct_pairs=z.select('w','w_b').unique().height)
        bank.write_parquet(WORK/f'{phase}-bank.parquet');z.write_parquet(WORK/f'{phase}-source.parquet')
        print(phase,audit[phase],flush=True)
    (HERE/'source.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':gather()
