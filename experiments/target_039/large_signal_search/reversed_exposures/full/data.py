"""Match exact opposed orderings; split on time and buyer before aggregating supervision."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...organic_choices.data import snapshots
from ..choices import CUT, FIELDS

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-reversed-full')
MANIFEST=Path('/tmp/avito-prospective-choices/inventory.json')
NPART=24


def paths():
    result=sorted(json.loads(MANIFEST.read_text()).values(),key=lambda p:Path(p).name)
    assert len(result)==512
    return result


def valid(df,eligible):
    feed=df['feed_id'].to_numpy()
    ix=np.searchsorted(eligible,feed).clip(0,len(eligible)-1)
    return df.filter(eligible[ix]==feed)


def stage():
    files=paths(); dest=WORK/'choices';dest.mkdir(parents=True,exist_ok=True)
    snapfile=WORK/'snapshots.parquet'; countfile=WORK/'snapshots.json'
    if not snapfile.exists():
        snap,audit=snapshots(files);snap.write_parquet(snapfile);countfile.write_text(json.dumps(audit))
    keep=pl.read_parquet(snapfile,columns=['feed_id'])['feed_id'].to_numpy()
    for j,path in enumerate(files):
        out=dest/f'{j:03d}.parquet'
        if out.exists():continue
        d=valid(pl.read_parquet(path,columns=['feed_id','timestamp','user_id',*FIELDS]),keep)
        d=(d.with_columns(pl.col('pos').list.max().alias('maxpos'),pl.col('pos').list.len().alias('size')).explode(FIELDS)
           .with_columns(pl.when(pl.col('target')>0).then(pl.col('pos')).max().over('feed_id').alias('reached'))
           .filter((pl.col('item_id')>0)&(pl.len().over('feed_id','item_id')==1)&(pl.col('maxpos')-pl.col('pos')>=4)))
        lhs=d.filter(pl.col('target')==1)
        rhs=d.filter(pl.col('target')==0).select('feed_id','category_id',pl.col('item_id').alias('nid'),pl.col('pos').alias('npos'))
        p=lhs.join(rhs,on=['feed_id','category_id'])
        x,y=p['item_id'].to_numpy(),p['nid'].to_numpy()
        key=np.minimum(x,y).astype('u8')<<np.uint64(32)|np.maximum(x,y).astype('u8')
        high,low=p['pos'].to_numpy(),p['npos'].to_numpy()
        winner=x<y;earlier=(high<low)==winner
        res=p.select('feed_id','timestamp','user_id','category_id','size','reached').with_columns(
            pl.Series('key',key),pl.Series('a_won',winner),pl.Series('a_before',earlier),
            pl.Series('top_pos',np.minimum(high,low)),pl.Series('bottom_pos',np.maximum(high,low)),
            (pl.col('timestamp')>=CUT).alias('held')).with_columns(
            (pl.col('key').hash(seed=785939)%NPART).cast(pl.UInt8).alias('bucket')).sort('bucket')
        temp=out.with_suffix('.tmp');res.write_parquet(temp,row_group_size=8192);temp.replace(out)
        if (j+1)%64==0: print('Decisive within-category shards',j+1,flush=True)


def panel():
    sources=str(WORK/'choices/*.parquet')
    dest=WORK/'panels';dest.mkdir(exist_ok=True)
    for b in range(NPART):
        out=dest/f'{b:02d}.parquet'
        if out.exists(): continue
        q=pl.scan_parquet(sources).filter(pl.col('bucket')==b).drop('bucket').collect(engine='streaming')
        keys=['key','category_id','held']
        reverse=q.group_by(keys).agg(pl.col('a_before').n_unique().alias('orders')).filter(pl.col('orders')==2).select(keys)
        q=q.join(reverse,on=keys,how='semi')
        cols=['feed_id','user_id','timestamp','top_pos','bottom_pos','size','a_won','reached']
        a=q.filter(pl.col('a_before'));c=q.filter(~pl.col('a_before')).select(*keys,*[pl.col(k).alias(k+'2') for k in cols])
        paired=a.join(c,on=keys).drop('a_before')
        assert paired.filter(pl.col('user_id')==pl.col('user_id2')).is_empty()
        fields=[(pl.col(k).cast(pl.Float64)+delta)/(pl.col(k+'2').cast(pl.Float64)+delta) for k,delta in [('top_pos',3),('bottom_pos',3),('size',0)]]
        clock=(pl.col('timestamp').cast(pl.Int64)-pl.col('timestamp2')).abs()
        paired=(paired.filter((clock>0)&(clock<=4*86400)&pl.all_horizontal([v.is_between(.5,2,closed='none') for v in fields]))
                .with_columns((fields[0].log().abs()+fields[1].log().abs()+.35*fields[2].log().abs()+.1*clock/(4*86400)).alias('distance'))
                .sort('key','held','distance','feed_id','feed_id2').unique(['key','held'],maintain_order=True,keep='first'))
        # Exclude any time-matched training pair even if it subsequently fails the support test.
        tr=paired.filter(~pl.col('held')); va=paired.filter(pl.col('held')).join(tr.select('key'),on='key',how='anti')
        paired=pl.concat([tr,va]).sort('key','held')
        rows=[paired.select(*keys,*[pl.col(k+(str(z+1) if z else '')).alias(k) for k in cols],pl.lit(z).alias('flip')) for z in [0,1]]
        df=pl.concat(rows).sort('held','key','flip')
        df.write_parquet(out)
        if (b+1)%4==0: print('Partition',b+1,'qualified panels in last bucket',len(paired),flush=True)
    out=pl.scan_parquet(str(dest/'*.parquet')).collect().sort('held','key','flip')
    assert out.height==2*out['key'].n_unique()
    assert not np.intersect1d(out.filter(pl.col('held'))['user_id'],out.filter(~pl.col('held'))['user_id']).size
    out.write_parquet(WORK/'panel.parquet')
    totals=pl.scan_parquet(sources).select(pl.len()).collect().item()
    n={str(h):out.filter(pl.col('held')==h)['key'].n_unique() for h in [False,True]}
    report={'observed_pairs_nonterminal_choices':totals,'calipered_pair_counts_by_held':n,'snapshots':json.loads((WORK/'snapshots.json').read_text())}
    (HERE/'panel.json').write_text(json.dumps(report,indent=2)+'\n');print('Panel counts',report,flush=True)
    return out


if __name__=='__main__':
    stage()
    panel()
