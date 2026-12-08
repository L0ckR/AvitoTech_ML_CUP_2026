"""Train matched candidate rankers using only post-discovery production feeds. Positions used for selection only."""
import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from .extract import HERE, WORK, CUT, INVENTORY
from .analyze import matched
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import calibration,components,official_scorer,ranked_metrics,KEYS,FIT_END,TUNE_END
from ...learner.fit import PREPARED


def main(opposite=False,scaled=False):
    raw,fit,anchor,bases,_=baselines();vu=raw.filter(pl.col('user_id')>0)['user_id'].unique()
    vals=pl.read_parquet(sorted((PREPARED/'val').glob('*.parquet'))).sort('feed_id','item_id')
    assert vals.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    inputs=[k for k in vals.columns if k not in ('feed_id','user_id','item_id','timestamp','target','pos')]
    time_scope=(pl.col('n')<=119) if scaled else (pl.col('time')>=CUT)
    selector=(pl.col('shape')>=.65) if scaled else ((pl.col('shape')>=.8) if opposite else (pl.col('shape')<=.4))
    gate=(pl.read_parquet(WORK/('all-dates.parquet' if scaled else 'gate.parquet')).filter(time_scope&~pl.col('uid').is_in(vu.implode()))
          .with_columns(selector.alias('select'),(pl.col('time')//86400).alias('day'),
                        pl.col('lastgap').clip(upper_bound=4).alias('lastgapbin')))
    paths=sorted(json.loads(Path('/tmp/avito-expand120-20261120/feature-inventory.json').read_text()).values());assert len(paths)==128
    inventory=json.loads(INVENTORY.read_text());available=pl.concat([pl.scan_parquet(source).select('feed_id').unique().collect() for source in paths])['feed_id']
    if not scaled: gate=gate.filter(pl.col('feed').is_in(available.implode()))
    pair=matched(gate,keys=('n','last','lastgapbin','pos_count','day')).select('feed','feed_ctrl')
    assert len(pair)>100
    if len(pair)>24000: pair=pair.sort(pl.col('feed').hash(seed=20261120)).head(24000)
    truth,f,i,t=[raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp')];st,ns=components(f)
    segment=(np.repeat(ns,ns)<=119) if scaled else np.ones(len(f),bool)
    from features import candidate_features
    from ..market.graph import RAW_TRAIN
    embdir=RAW_TRAIN/'item_embeddings';meta=json.loads((embdir/'data.meta').read_text());emb=np.memmap(embdir/'data.memmap',dtype=meta['dtype'],mode='r',shape=tuple(meta['shape']))
    report=dict(pairs=len(pair),training={},waves={});sco=dict(bases);ev=vals.select(inputs).to_numpy()
    for arm,col in [('mask','feed'),('control','feed_ctrl')]:
        ids=pair[col];blocks=[]
        for source in paths:
            q=pl.scan_parquet(source).filter(pl.col('feed_id').is_in(ids.implode()))
            if scaled and 'target' not in q.collect_schema():
                # Existing extra-shard cache includes only long feeds; reconstruct the short lists from raw training data.
                frame=pl.scan_parquet(inventory[Path(source).name]).filter(pl.col('feed_id').is_in(ids.implode())).collect()
                if not len(frame):continue
                tmp=WORK/('raw-scaled-'+arm+'.parquet');frame.write_parquet(tmp);q=candidate_features(tmp,emb).lazy()
            elif 'target' not in q.collect_schema():
                labels=pl.scan_parquet(inventory[Path(source).name]).filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id','item_id','target').explode('item_id','target')
                q=q.join(labels,on=['feed_id','item_id'],how='left',validate='1:1')
            q=q.select('feed_id','item_id','target',*inputs).collect();assert q['target'].null_count()==0
            if len(q):blocks.append(q)
        d=pl.concat(blocks).sort('feed_id','item_id');assert d['feed_id'].n_unique()==len(pair)
        count=d.group_by('feed_id',maintain_order=True).len()['len'].to_numpy();target=d['target'].to_numpy();mat=d.select(inputs).to_numpy(); del blocks,d
        ranker=lgb.train(dict(objective='lambdarank',learning_rate=.045,num_leaves=15,min_data_in_leaf=100,lambda_l2=4,num_threads=3,verbosity=-1,deterministic=True,force_col_wise=True,seed=666),lgb.Dataset(mat,label=target,group=count,feature_name=inputs,categorical_feature=['category_id']),num_boost_round=112)
        del mat
        pred=ranker.predict(ev,num_threads=3);sco[arm]=pred
        report['training'][arm]={'feeds':len(count),'rows':int(count.sum()),'positives':int(target.sum()),'weights':{}}
        for base,a in [('choice_release',bases['choice_release'].astype(float)),('public_predecessor',anchor)]:
            sco[base+'+'+arm],weights=calibration(a,pred,truth,f,fit&segment,st,ns);sco[base+'+'+arm][~segment]=bases[base][~segment];report['training'][arm]['weights'][base]=weights
    assert [report['training']['mask'][k] for k in ('rows','positives')]==[report['training']['control'][k] for k in ('rows','positives')]
    judge=official_scorer()
    for wave,use in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        nd,top={},{};yy=truth[use]; ff=f[use];ii=i[use]
        fr=pl.DataFrame({'feed_id':ff,'target':yy})
        for k,v in sco.items():
            nd[k],top[k]=ranked_metrics(v[use],ff,ii,yy);official=judge(fr.with_columns(pl.Series('score',v[use].astype('f4'))))
            np.testing.assert_allclose(nd[k].mean(),official['ndcg'],rtol=0,atol=1e-12)
        metrics=dict(ndcg={k:float(v.mean()) for k,v in nd.items()})
        for name in ('choice_release','public_predecessor'):
            delta=nd[name+'+mask']-nd[name];d=nd[name+'+mask']-nd[name+'+control'];a,b=yy[top[name+'+mask']],yy[top[name]]
            eligible=segment[use][components(ff)[0]]
            metrics[name]=dict(vs_base=float(delta.mean()),vs_control=float(d.mean()),segment_feeds=int(eligible.sum()),segment_vs_base=float(delta[eligible].mean()),segment_vs_control=float(d[eligible].mean()),top1_fixed=int(((a>0)&(b==0)).sum()),top1_lost=int(((a==0)&(b>0)).sum()))
        report['waves'][wave]=metrics
    (HERE/('ranking-scaled.json' if scaled else ('ranking-opposite.json' if opposite else 'ranking.json'))).write_text(json.dumps(report,indent=2)+'\n');print('done',report['waves'],flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--opposite',action='store_true');parser.add_argument('--scaled',action='store_true');o=parser.parse_args();main(o.opposite,o.scaled)
