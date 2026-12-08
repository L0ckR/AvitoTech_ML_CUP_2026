from pathlib import Path
import json
import numpy as np
import polars as pl
from ..shared_assortment.stage import FILES
from ..exact_covisits.release.features import TEST
from ..assortment_change.data import WORK as SOURCE
from ..former_rivals.build import EPOCH

WORK=Path('/tmp/avito-observed-replacement')
HERE=Path(__file__).resolve().parent
COLS=['item_id','item_id__embedding_idx','category_id','pos','target']

def stage():
    WORK.mkdir(exist_ok=True)
    test=pl.scan_parquet(str(TEST/'*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    src=pl.read_parquet(SOURCE/'source-pairs.parquet').select('feed_id','user_id','prior_feed','timestamp','prior_timestamp')
    src=src.filter((~pl.col('user_id').is_in(test.implode())) & (pl.col('timestamp')-pl.col('prior_timestamp')).is_between(86400,7*86400))
    assert src['user_id'].n_unique()==len(src) and src['prior_feed'].n_unique()==len(src)
    k=np.sort(np.r_[src['feed_id'],src['prior_feed']])
    assert len(np.unique(k))==len(k)
    src.write_parquet(WORK/'transitions.parquet')
    selected=pl.Series('feed_id',k).implode();first=np.full(120000000,255,'u1')
    chunks=[];allrows=0
    for j,path in enumerate(FILES):
        raw=pl.read_parquet(path,columns=['feed_id','timestamp',*COLS])
        ids=raw['item_id'].explode().to_numpy()
        count=raw['item_id'].list.len().to_numpy()
        assert ids.min()>=0 and ids.max()<len(first)
        day=np.repeat((raw['timestamp'].to_numpy()//86400-EPOCH).astype('u1'),count)
        assert day.max()<16
        np.minimum.at(first,ids,day);allrows+=len(ids)
        need=raw.filter(pl.col('feed_id').is_in(selected)).select('feed_id',*COLS)
        chunks.append(need)
        if (j+1)%128==0: print('input shards',j+1,allrows,flush=True)
    np.save(WORK/'first_day.npy',first)
    full=pl.concat(chunks).sort('feed_id');del chunks
    np.testing.assert_array_equal(full['feed_id'].to_numpy(),k)
    offsets=np.r_[0,full['pos'].list.len().to_numpy().cumsum(dtype='i8')]
    p=full['pos'].explode().to_numpy()
    # Original raw menu arrays may be unsorted. All comparisons use raw positions, independent of storage order.
    np.save(WORK/'feed.npy',k);np.save(WORK/'offsets.npy',offsets)
    for col in COLS:
        v=full[col].explode().to_numpy();assert len(v)==offsets[-1];np.save(WORK/(col+'.npy'),v)
    report=dict(shards=len(FILES),transition_users=len(src),raw_rows=allrows,paired_source_rows=int(offsets[-1]))
    (HERE/'inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    print('stage complete',report,flush=True)

if __name__=='__main__':stage()
