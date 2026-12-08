"""Exposure robustness from an independent positive later in the feed, optionally in a different category."""
import json
import numpy as np
import polars as pl
from .dataset import WORK,STAGE


def main():
    paths=sorted(json.loads((STAGE/'inventory.json').read_text()).values());out=[]
    for path in paths:
        d=(pl.scan_parquet(path).select('feed_id','pos','category_id','target').explode('pos','category_id','target').filter(pl.col('target')>0)
           .group_by('feed_id','category_id').agg(pl.col('pos').max()).sort('feed_id','pos',descending=[False,True])
           .group_by('feed_id',maintain_order=True).agg(pl.col('category_id').first().alias('last_cat'),pl.col('pos').first().alias('last_pos'),pl.col('pos').get(1,null_on_oob=True).fill_null(-1).alias('other_pos')).collect())
        out.append(d)
    pl.concat(out).write_parquet(WORK/'continuation.parquet')

if __name__=='__main__':main()
