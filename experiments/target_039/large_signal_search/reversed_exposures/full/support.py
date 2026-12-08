"""Count all support exposures for every matched unordered pair; includes two negatives and ties."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,CUT,paths,valid,FIELDS


def support():
    files=paths();panel=pl.read_parquet(WORK/'panel.parquet')
    edges=panel.select('key','category_id','held').unique().with_columns(
        (pl.col('key')//(2**32)).cast(pl.Int32).alias('a'),(pl.col('key')%(2**32)).cast(pl.Int32).alias('b'))
    deg=pl.concat([edges['a'].rename('id'),edges['b'].rename('id')]).value_counts().rename({'count':'degree'})
    edges=(edges.join(deg.rename({'id':'a','degree':'da'}),on='a').join(deg.rename({'id':'b','degree':'db'}),on='b')
        .with_columns((pl.col('da')<=pl.col('db')).alias('anchor_is_a'))
        .with_columns(pl.when(pl.col('anchor_is_a')).then('a').otherwise('b').alias('anchor'),
                      pl.when(pl.col('anchor_is_a')).then('b').otherwise('a').alias('alt'))
        .select('key','category_id','held','anchor','alt','anchor_is_a'))
    ids=np.sort(np.unique(np.r_[edges['anchor'],edges['alt']]))
    users=pl.read_parquet(WORK/'snapshots.parquet',columns=['feed_id'])['feed_id'].to_numpy()
    dest=WORK/'support';dest.mkdir(exist_ok=True)
    for j,path in enumerate(files):
        out=dest/f'{j:03d}.parquet'
        if out.exists():continue
        d=valid(pl.read_parquet(path,columns=['feed_id','timestamp',*FIELDS]),users)
        d=(d.with_columns(pl.col('pos').list.max().alias('maxpos')).explode(FIELDS).with_columns(
               pl.when(pl.col('target')>0).then(pl.col('pos')).max().over('feed_id').alias('reach'),
               (pl.col('timestamp')>=CUT).alias('held'))
           .filter((pl.len().over('feed_id','item_id')==1)&(pl.col('maxpos')-pl.col('pos')>=4)))
        ix=np.searchsorted(ids,d['item_id'].to_numpy()).clip(0,len(ids)-1)
        d=d.filter(ids[ix]==d['item_id'].to_numpy()).with_columns(pl.col('item_id').cast(pl.Int32))
        group=['category_id','held']
        matches=(d.rename({'item_id':'anchor'}).join(edges,on=['anchor',*group])
                .join(d.select('feed_id','category_id',pl.col('item_id').alias('alt'),pl.col('pos').alias('q'),pl.col('target').alias('z')),
                      on=['feed_id','alt','category_id'])
                .with_columns(((pl.col('pos')<pl.col('q'))==pl.col('anchor_is_a')).alias('forward'),
                      (pl.max_horizontal('pos','q')<=pl.col('reach')).fill_null(False).alias('visible'),
                      ((pl.col('target')+pl.col('z'))==1).alias('decisive')))
        result=matches.group_by('key','held').agg(pl.len().alias('n'),pl.col('forward').sum().alias('f'),
            pl.col('visible').sum().alias('nv'),(pl.col('forward')&pl.col('visible')).sum().alias('fv'),
            pl.col('decisive').sum().alias('ndec'),(pl.col('visible')&pl.col('decisive')).sum().alias('ndecv'))
        result.write_parquet(out)
        if (j+1)%64==0:print('Every logged exposure for matched panels, shards',j+1,flush=True)
    cols=['n','f','nv','fv','ndec','ndecv']
    agg=pl.scan_parquet(str(dest/'*.parquet')).group_by('key','held').agg(pl.col(cols).sum()).collect()
    def fine(n,f):return (pl.min_horizontal(f,pl.col(n)-pl.col(f))>=2)&(pl.col(f)/pl.col(n)).is_between(.2,.8)
    agg=agg.with_columns(fine('n','f').alias('supported'),fine('nv','fv').fill_null(False).alias('visible_support'))
    assert len(agg)==len(edges) and agg['n'].min()>=2
    panel=(panel.join(agg,on=['key','held'],validate='m:1').sort('held','key','flip')
           .with_columns((pl.col('bottom_pos')<=pl.col('reached')).all().over('key').alias('both_reached'),
                (pl.col('a_won').n_unique().over('key')==2).alias('discordant')))
    panel.write_parquet(WORK/'support.parquet')
    q=panel.filter(pl.col('flip')==0)
    out={'earliest_snapshots':json.loads((WORK/'snapshots.json').read_text()),'groups':{}}
    for nm,zz in [('all',q),('supported',q.filter(pl.col('supported'))),('supported_both_reached',q.filter(pl.col('supported')&pl.col('both_reached'))),
                  ('supported_visibility_reexposure',q.filter(pl.col('supported')&pl.col('both_reached')&pl.col('visible_support')))]:
        out['groups'][nm]=zz.group_by('held').agg(pl.len().alias('pairs'),pl.col('discordant').sum().alias('different_winners'),
            (pl.col('a_won')&pl.col('discordant')).sum().alias('earlier_wins_both'),pl.col(cols).sum()).sort('held').to_dicts()
    (HERE/'support.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
    witness=(panel.filter(pl.col('supported')).group_by('key','held').agg(
            (pl.col('bottom_pos')<pl.col('reached')).all().alias('independent'),
            pl.col('discordant').first(),pl.col('a_won').first().alias('early'))
        .filter(pl.col('independent')).group_by('held').agg(pl.len().alias('pairs'),
            pl.col('discordant').sum().alias('discordant'),(pl.col('early')&pl.col('discordant')).sum().alias('twice_earlier'))
        .sort('held').to_dicts())
    (HERE/'independent_visibility.json').write_text(json.dumps(witness,indent=2)+'\n')


if __name__=='__main__':support()
