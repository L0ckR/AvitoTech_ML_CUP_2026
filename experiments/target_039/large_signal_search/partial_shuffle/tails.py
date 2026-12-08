"""Select a weakly ordered tail on odd slots; confirm on positions hidden from the selector."""
import json

import numpy as np
import polars as pl

from .profile import CUT, HERE, INVENTORY, SCORES, WORK


def zscore(x, positions, index, choose):
    n = np.bincount(index,weights=choose)
    sx = np.bincount(index,weights=choose*x)
    sy = np.bincount(index,weights=choose*positions)
    xx = np.bincount(index,weights=choose*x*x)-sx*sx/n.clip(1)
    yy = np.bincount(index,weights=choose*positions*positions)-sy*sy/n.clip(1)
    xy = np.bincount(index,weights=choose*x*positions)-sx*sy/n.clip(1)
    return -np.sqrt((n-1).clip(0))*xy/np.sqrt((xx*yy).clip(1e-12))


def run():
    score=pl.read_parquet(sorted(SCORES.glob('part-*.parquet'))).filter(pl.col('rank2').list.len()>=110)
    raw=json.loads(INVENTORY.read_text())
    result=[]
    rng=np.random.default_rng(44107)
    for p in raw.values():
        feed=(pl.scan_parquet(p).filter(pl.col('feed_id').is_in(score['feed_id'].implode()))
              .select('feed_id','pos','target').collect().join(score,on='feed_id').sort('feed_id'))
        if not len(feed): continue
        d=feed.select('feed_id','pos','target').explode('pos','target').sort('feed_id','pos')
        sz=feed['pos'].list.len().to_numpy().astype(np.int64)
        index=np.repeat(np.arange(len(feed),dtype=np.int32),sz)
        positions=d['pos'].to_numpy().astype(np.float64)
        teacher=feed.select('rank2').explode('rank2')['rank2'].to_numpy().astype(float)
        y=d['target'].to_numpy().astype(int)
        prefix=positions<30
        odd=(positions%2)==1
        suffix=~prefix
        hid=suffix & ~odd
        offs=np.r_[0,np.cumsum(sz)[:-1]]
        null=teacher.copy()
        # Preserve each feed's actual prefix and tail score distributions in the permutation.
        # As a positive control, partially order 25% of originally permuted tail slots.
        inj=null.copy()
        for a,b in zip(offs,offs+sz):
            ix=np.arange(a,b)[suffix[a:b]]
            v=rng.permutation(teacher[ix])
            null[ix]=v
            sampled=np.sort(rng.choice(len(ix),len(ix)//4,replace=False))
            v[sampled]=np.sort(v[sampled])[::-1]
            inj[ix]=v
        summ=lambda mask,weights=None: np.bincount(index,weights=mask if weights is None else mask*weights)
        part=feed.select('feed_id','timestamp').with_columns(
            pl.Series('prefix_z',zscore(teacher,positions,index,prefix)),
            pl.Series('tail_train_z',zscore(teacher,positions,index,suffix & odd)),
            pl.Series('tail_confirm_z',zscore(teacher,positions,index,hid)),
            pl.Series('null_confirm_z',zscore(null,positions,index,hid)),
            pl.Series('inject_confirm_z',zscore(inj,positions,index,hid)),
            pl.Series('tail_positions',summ(suffix).astype(int)),
            pl.Series('tail_targets',summ(suffix,y).astype(int)),
            pl.Series('confirm_targets',summ(hid,y).astype(int)),
            pl.Series('confirm_positions',summ(hid).astype(int)))
        result.append(part)
    result=pl.concat(result).sort('feed_id')
    hist=pl.read_parquet('experiments/target_039/position_permutation/per_feed.parquet',columns=['feed_id','central80'])
    result=result.join(hist,on='feed_id',validate='1:1')
    result.write_parquet(WORK/'tails.parquet')
    output={}
    for name,date in [('early',pl.col('timestamp')<CUT),('late',pl.col('timestamp')>=CUT)]:
        wave=result.filter(date)
        output[name]={}
        for cohort,cond in [('all',pl.lit(True)),('ordered_prefix',pl.col('prefix_z')>=1.645),
                            ('select', (pl.col('prefix_z')>=1.645)&(pl.col('tail_train_z').abs()<=1.282)),
                            ('extension', (pl.col('prefix_z')>=1.645)&(pl.col('tail_train_z').abs()<=1.282)&~pl.col('central80'))]:
            d=wave.filter(cond)
            output[name][cohort]={'n':len(d),'tail_positives':d['tail_targets'].sum(),'tail_candidates':d['tail_positions'].sum(),
                                  'confirm_positives':d['confirm_targets'].sum(), 'confirm_candidates':d['confirm_positions'].sum()}
            for col in ('prefix_z','tail_train_z','tail_confirm_z','null_confirm_z','inject_confirm_z'):
                x=d[col].to_numpy()
                output[name][cohort][col]={'avg':float(x.mean()),'strong_positive':float((x>=1.645).mean()),
                                           'central80':float((abs(x)<=1.282).mean())}
    (HERE/'tails.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v['extension'] for k,v in output.items()}))


if __name__=='__main__':
    run()
