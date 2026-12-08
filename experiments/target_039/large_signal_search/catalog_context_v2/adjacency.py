"""Short-distance item coherence from the original train fields, independently of labels."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .build import HERE

def main():
    paths=sorted(Path('/tmp/avito-ml-cup-2026/neural-raw/train/impressions').glob('*.parquet'))[:8]
    columns=['feed_id','timestamp','item_id','item_id__embedding_idx','category_id']
    z=(pl.read_parquet(paths,columns=columns).explode(*columns[2:]).filter((pl.col(columns[2])>0)&(pl.col(columns[3])>=0))
       .unique('item_id',keep='first',maintain_order=True))
    out={}
    for col in ['item_id','item_id__embedding_idx']:
        d=z.sort(col);coord=d[col].to_numpy();cat=d['category_id'].to_numpy();t=d['timestamp'].to_numpy();f=d['feed_id'].to_numpy()
        src=np.flatnonzero(np.diff(coord)==1);ref=np.arange(len(d)-1)
        rng=np.random.default_rng(931112)
        dst=rng.permutation(len(d))
        def metrics(left,right):
            return {'pairs':len(left),'same_category':float((cat[left]==cat[right]).mean()),
                    'same_feed':float((f[left]==f[right]).mean()),'mean_days_gap':float((np.abs(t[left]-t[right])/86400).mean())}
        out[col]={'adjacent':metrics(src,src+1),'random':metrics(ref,dst[:-1])}
    (HERE/'adjacency.json').write_text(json.dumps({'source_shards':len(paths),'distinct_item_ids':len(z),'relationships':out},indent=2)+'\n')
if __name__=='__main__':main()
