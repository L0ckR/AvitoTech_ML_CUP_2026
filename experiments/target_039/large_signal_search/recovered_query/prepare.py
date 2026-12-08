"""Identify each buyer's first later action from overlapping production histories."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..market.graph import ROSTER, RAW_VAL

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-recovered-query')
HISTORY=['history__'+x for x in ('item_id','event_type','event_source','item_id__embedding_idx','category_id')]


def main():
    WORK.mkdir(exist_ok=True)
    files=list(json.loads(ROSTER.read_text()).values())
    known=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').unique().filter(pl.col('user_id')>0).collect()['user_id']
    df=pl.scan_parquet(files).filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(known.implode()))
    meta=df.select('feed_id','user_id','timestamp').sort('user_id','timestamp','feed_id').collect()
    meta=meta.with_columns(pl.col('timestamp').shift(-1).over('user_id').alias('after'),pl.col('feed_id').shift(-1).over('user_id').alias('next'))
    pairs=meta.filter((pl.col('after')-pl.col('timestamp')).is_between(1,7*86400))
    ids=pl.concat([pairs['feed_id'],pairs['next'].alias('feed_id')]).unique()
    rows=df.filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id',*HISTORY).collect().sort('feed_id')
    lookup={k:i for i,k in enumerate(rows['feed_id'])}
    found=[]
    for now,uid,t,ts,future in pairs.iter_rows():
        old,nxt=lookup[now],lookup[future]
        def values(i,column):
            z=rows[column][i]
            return z.to_numpy()
        a=values(old,HISTORY[0])[:8]
        b=values(nxt,HISTORY[0])
        if len(a)!=8 or len(np.unique(a[a>0]))<3: continue
        locations=np.flatnonzero(b==a[0])
        matches=[i for i in locations if i+8<=len(b) and np.array_equal(b[i:i+8],a) and
                 all(np.array_equal(values(old,k)[:8],values(nxt,k)[i:i+8]) for k in HISTORY[1:3])]
        if len(matches)!=1 or matches[0]==0: continue
        # The oldest event preceding the old history's anchor is the first logged later action.
        p=matches[0]-1
        ix=int(values(nxt,HISTORY[3])[p]); c=int(values(nxt,HISTORY[4])[p]); item=int(b[p])
        if ix>=0 and item>0:
            found.append(dict(feed_id=now,user_id=uid,timestamp=t,future_timestamp=ts,future_ix=ix,future_cat=c,
                              future_item=item,future_event=int(values(nxt,HISTORY[1])[p])))
    targets=pl.DataFrame(found).with_columns(pl.col('feed_id','user_id','timestamp').cast(pl.Int32))
    features=['feed_id','user_embedding','item_id__embedding_idx','category_id','f1','f2','history__item_id__embedding_idx','history__category_id']
    keep=df.filter(pl.col('feed_id').is_in(targets['feed_id'].implode())).select(features).collect()
    data=targets.join(keep,on='feed_id',validate='1:1').sort('feed_id')
    data.write_parquet(WORK/'production.parquet')
    info=dict(raw_feeds=len(meta),shards=len(files),chronological_pairs=len(pairs),anchored_action=len(data),distinct_buyers=data['user_id'].n_unique(),
              latest_followup=data['future_timestamp'].max(),earliest_val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select(pl.col('timestamp').min()).collect().item())
    assert info['latest_followup'] < info['earliest_val']
    print(info,flush=True)
    (HERE/'pairs.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    main()
