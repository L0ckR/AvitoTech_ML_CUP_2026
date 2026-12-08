"""Draw two candidates per topic independently of randomized outcomes; condition on a single winning topic."""
import numpy as np
import polars as pl
from .model import WORK,baselines
def prepare():
    raw,fit,_,_,_=baselines()
    val=WORK/'val';root=WORK/'randomized';root.mkdir(exist_ok=True)
    for k in ['items','history','user','meta']:
        link=root/(k+'.bin')
        if not link.exists():link.symlink_to(val/(k+'.bin'))
    rows=pl.read_parquet(val/'rows.parquet')
    keys=['feed_id','item_id'];assert rows.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    x=rows.with_columns(pl.Series('target',raw['target']),pl.Series('fit',fit)).filter(pl.col('fit')&(pl.col('node')>=0)&(pl.col('item_id')>0))
    rng=np.random.default_rng(211017);parts=[]
    for it in range(3):
        a=(x.with_columns(pl.Series('draw',rng.random(len(x)))).sort('q','node','draw')
           .group_by('q','node',maintain_order=True).agg(pl.col('base').head(2),pl.col('target').head(2))
           .filter(pl.col('target').list.len()==2).with_columns((pl.col('target').list.sum()>0).alias('hit'),
                        pl.col('base').list.eval(pl.element().cast(pl.Float64).exp()).list.sum().log().alias('prior'))
           .select('q','node','hit','prior'))
        pos=a.filter(pl.col('hit')).select('q',pl.col('node').alias('winner'),pl.col('prior').alias('wprior'))
        neg=a.filter(~pl.col('hit')).select('q',pl.col('node').alias('loser'),pl.col('prior').alias('lprior'))
        pairs=pos.join(neg,on='q').with_columns(pl.min_horizontal('winner','loser').alias('outer'),pl.max_horizontal('winner','loser').alias('inner'))
        parts.append(pairs.select('q','outer','inner',(pl.col('winner')==pl.col('outer')).cast(pl.Int8).alias('won'),
                            pl.when(pl.col('winner')==pl.col('outer')).then(pl.col('wprior')-pl.col('lprior')).otherwise(pl.col('lprior')-pl.col('wprior')).alias('offset')))
    df=pl.concat(parts).sort('q','outer','inner')
    source=pl.read_parquet(val/'meta.parquet').select('q','feed_id','timestamp','user_id','n')
    df=df.join(source,on='q',validate='m:1',maintain_order='left');df.write_parquet(root/'pairs.parquet')
    df.select('q','outer','inner').to_numpy().astype('i4').tofile(root/'pairs.bin')
    print('training pairs across 3 independent draws',len(df),'feeds',df['q'].n_unique(),flush=True)
if __name__=='__main__':prepare()
