"""Match opposite choices for the same outer and inner topics at nearly the same raw exposure slots."""
import json
import numpy as np
import polars as pl
from .model import HERE,WORK,CUT

def match(df,strict=False):
    d=df.with_row_index('row').with_columns((pl.col('timestamp')>=CUT).alias('late'),(pl.col('timestamp')//(3*86400)).alias('window'))
    cols=['late','outer','inner','window']
    if strict:cols+=['p0','p1','p2','p3']
    else:
        d=d.with_columns((pl.col('p0')//4).alias('start'),((pl.col('p3')-pl.col('p0'))//4).alias('width'),
                         ((pl.col('p1')-pl.col('p0'))//2).alias('space'))
        cols+=['start','width','space']
    def side(y):
        return (d.filter(pl.col('winner')==y).sort(*cols,pl.col('feed_id').hash(seed=113011))
                .with_columns(pl.int_range(pl.len()).over(cols).alias('k'))
                .select(*cols,'k',pl.col('row').alias('positive' if y else 'negative')))
    pairs=side(1).join(side(0),on=[*cols,'k'],validate='1:1').sort('positive')
    a,b=[pairs[k].to_numpy() for k in ('positive','negative')];uid=df['user_id'].to_numpy()
    assert np.all(uid[a]!=uid[b])
    for c in ('outer','inner'):assert np.array_equal(df[c].to_numpy()[a],df[c].to_numpy()[b])
    pos=df.select('p0','p1','p2','p3').to_numpy()
    dr=abs(pos[a]-pos[b]);ts=df['timestamp'].to_numpy()
    return pairs,dict(pairs=len(pairs),early=int((~pairs['late']).sum()),late=int(pairs['late'].sum()),different_buyers=int(np.unique(np.r_[uid[a],uid[b]]).size),
             median_abs_position=np.median(dr,axis=0).tolist(),max_abs_position=dr.max(0).tolist(),
             median_hours=float(np.median(np.abs(ts[a]-ts[b]))/3600),same_all_slots=int((dr.max(1)==0).sum()))
def main():
    tr=pl.read_parquet(WORK/'source/pairs.parquet');out={}
    for k,strict in [('balanced',False),('identical',True)]:
        pairs,out[k]=match(tr,strict);pairs.write_parquet(WORK/('mirror-'+k+'.parquet'))
    (HERE/'mirror-data.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
