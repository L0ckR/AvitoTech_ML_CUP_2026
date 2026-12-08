"""Coverage and direct utility if only an exact pair learned before the public validation is transferred."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END


def main():
    panel=pl.read_parquet(WORK/'support.parquet').filter(pl.col('supported')&~pl.col('held')).sort('key','flip')
    e=panel.group_by('key').agg(pl.col('a_won').n_unique().alias('outcomes'),pl.col('a_won').first())
    e=e.with_columns((pl.col('key')//(2**32)).cast(pl.Int64).alias('a'),(pl.col('key')%(2**32)).cast(pl.Int64).alias('b'))
    src,fit,_,pred,_=baselines()
    raw=src.select('feed_id','item_id','timestamp','target').with_columns(pl.Series('score',pred['choice_release']))
    p=(raw.rename({'item_id':'a','score':'s1','target':'t1'}).join(e,on='a')
       .join(raw.select('feed_id',pl.col('item_id').alias('b'),pl.col('score').alias('s2'),pl.col('target').alias('t2')),on=['b','feed_id']))
    out={}
    for name,sel in [('early',(pl.col('timestamp')>FIT_END)&(pl.col('timestamp')<=TUNE_END)),('late',pl.col('timestamp')>TUNE_END)]:
        q=p.filter(sel)
        z=q.filter(pl.col('outcomes')==1);d=z.filter(pl.col('t1')!=pl.col('t2'))
        if len(d):
            y=d['t1'].to_numpy();s=d['s1'].to_numpy()-d['s2'].to_numpy()
            exact=(d['a_won'].to_numpy()==y).astype(float);base=((s>0)==y).astype(float);base[s==0]=.5
        else:exact=base=np.array([])
        out[name]={'earlier_supported_edges':len(e),'held_matched_exposures':len(q),'held_feeds_any':q['feed_id'].n_unique(),
                   'consistent_pair_exposures':len(z),'held_feeds_consistent':z['feed_id'].n_unique(),
                   'consistent_exact_decisive_choices':len(d),'feeds_consistent_decisive':d['feed_id'].n_unique(),
                   'pair_accuracy_consensus':float(exact.mean()) if len(d) else None,'pair_accuracy_release':float(base.mean()) if len(d) else None}
    (HERE/'overlap.json').write_text(json.dumps(out,indent=2)+'\n');print('Exact pair overlap',out,flush=True)


if __name__=='__main__':main()
