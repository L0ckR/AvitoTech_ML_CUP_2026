"""Inspect archive schemas and recover pre-show history snapshots of known returning buyers."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.data import FILES
from ..exact_covisits.release.features import VAL,TEST
from ..market.graph import RAW_TRAIN,RAW_VAL

WORK=Path('/tmp/avito-modality-audit');HERE=Path(__file__).resolve().parent
EV=['history__item_id','history__category_id','history__event_type','history__event_source','history__item_id__embedding_idx']


def main():
    WORK.mkdir(exist_ok=True)
    val=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_id','timestamp',*EV,'item_id','category_id','item_id__embedding_idx']).sort('feed_id')
    test=pl.read_parquet(str(TEST/'*.parquet'),columns=['feed_id','user_id','timestamp',*EV,'item_id','category_id','item_id__embedding_idx']).sort('feed_id')
    report={}
    for k,paths,root in [('train',FILES,RAW_TRAIN/'item_embeddings'),('val',sorted(VAL.glob('*.parquet')),RAW_VAL),
                         ('test',sorted(TEST.glob('*.parquet')),TEST.parent/'item_embeddings')]:
        schema=pl.read_parquet_schema(paths[0])
        for p in paths[1:]:assert pl.read_parquet_schema(p)==schema
        counts=pl.scan_parquet(paths).select(pl.len().alias('n'),pl.col('item_id').list.len().sum().alias('items'),
                       pl.col(EV[0]).list.len().sum().alias('history'),pl.col('timestamp').min().alias('from'),
                       pl.col('timestamp').max().alias('to')).collect().to_dicts()[0]
        report[k]={'shards':len(paths),**counts,'fields':{x:str(t) for x,t in schema.items()},'item_table':json.loads((root/'data.meta').read_text())}
    users=pl.concat([val,test]).filter(pl.col('user_id')>0)['user_id'].unique()
    hist=(pl.scan_parquet(FILES).select('user_id','feed_id','timestamp',*EV).filter(pl.col('user_id').is_in(users.implode())).collect()
          .sort('user_id','timestamp','feed_id',descending=[False,True,False]))
    assert hist['timestamp'].max()<val['timestamp'].min() and hist['timestamp'].max()<test['timestamp'].min()
    hist.write_parquet(WORK/'past.parquet')
    for name,z in [('val',val),('test',test)]:z.write_parquet(WORK/(name+'.parquet'))
    report['retrieved_earlier_profiles']=len(hist)
    (HERE/'inventory.json').write_text(json.dumps(report,indent=2)+'\n');print({k:(v['n'],v['shards']) for k,v in report.items() if isinstance(v,dict)},len(hist),flush=True)

if __name__=='__main__':main()
