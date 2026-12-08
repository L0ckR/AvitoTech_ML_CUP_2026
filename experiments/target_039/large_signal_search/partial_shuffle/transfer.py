"""Fit on withheld even slots in loose tails and comparable ordered tails, test on the full official random slates."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, PREPARED, SEEDS, TUNE_END
from experiments.neural_fulltrain_20261117.compare import ordinal
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.target_039.position_permutation.refit.evaluate import official_scorer
from ..learning.terminal_choice import anchor_scores,calibrate,ndcg
from .profile import HERE,WORK


def paired_arms():
    x=pl.read_parquet(WORK/'tails.parquet').filter((pl.col('prefix_z')>=1.645) & (~pl.col('central80')) &
                                                  (pl.col('confirm_targets')>0)).with_columns(
        (pl.col('timestamp')//86400).alias('day'), (pl.col('confirm_positions')//10).alias('size'),
        ((pl.col('prefix_z')-1.645)*2).cast(pl.Int32).clip(0,6).alias('gradient_bin'),
        (pl.col('tail_train_z').abs()<=1.282).alias('weak'),
        pl.col('feed_id').hash(seed=439123).alias('pair_order'))
    keys=['day','size','confirm_targets','gradient_bin']
    x=x.with_columns(pl.col('pair_order').rank('ordinal').over(*keys,'weak').alias('idx'))
    left=x.filter(pl.col('weak')).select(*keys,'idx',pl.col('feed_id').alias('select'))
    right=x.filter(~pl.col('weak')).select(*keys,'idx',pl.col('feed_id').alias('ctrl'))
    return left.join(right,on=keys+['idx'],validate='1:1')


def main():
    pairs=paired_arms()
    val=pl.read_parquet(sorted((PREPARED/'val').glob('*.parquet'))).sort(KEYS)
    feats=[c for c in val.columns if c not in ['feed_id','item_id','target','timestamp','user_id']]
    arms={}
    report={'pairs':len(pairs),'training':{}}
    for a in ['select','ctrl']:
        d=(pl.scan_parquet(str(PREPARED/'train/*.parquet'))
           .filter(pl.col('feed_id').is_in(pairs[a].implode())&(pl.col('pos')>=30)&(pl.col('pos')%2==0))
           .select('feed_id','item_id','target','timestamp','user_id',*feats).sort(KEYS).collect())
        assert d['feed_id'].n_unique()==len(pairs)
        assert d['timestamp'].max()<val['timestamp'].min()
        assert not (set(d['user_id']) & set(val['user_id']) - {0})
        counts=d.group_by('feed_id',maintain_order=True).len()['len'].to_numpy()
        model=lgb.train(dict(objective='lambdarank',learning_rate=.045,num_leaves=15,min_data_in_leaf=100,
                lambda_l2=4,num_threads=3,verbosity=-1,deterministic=True,force_col_wise=True,seed=666),
                lgb.Dataset(d.select(feats).to_numpy(),label=d['target'].to_numpy(),group=counts,
                            feature_name=feats,categorical_feature=['category_id']),num_boost_round=112)
        arms[a]=model.predict(val.select(feats).to_numpy(),num_threads=3)
        report['training'][a]={'rows':len(d),'positives':d['target'].sum(),'feeds':len(counts)}
    raw,_,_,current,_,_,_=reference()
    before=val['timestamp'].to_numpy()<=FIT_END
    prior=val.filter(before)
    held=val.filter(~before)
    assert held.select(*KEYS,'target').cast(raw.select(*KEYS,'target').schema).equals(raw.select(*KEYS,'target'))
    feed,item=prior['feed_id'].to_numpy(),prior['item_id'].to_numpy()
    ranks=[]
    for seed in SEEDS:
        df=pl.read_parquet(OOF/f'oof_nn_seed-{seed}.parquet').sort(KEYS)
        assert prior.select(*KEYS,'target').equals(df.select(*KEYS,'target'))
        ranks.append(ordinal(feed,item,df['score'].to_numpy()))
    past=ordinal(feed,item,np.mean(ranks,axis=0))
    clean=~prior['user_id'].is_in(held.filter(pl.col('user_id')>0)['user_id'].unique().implode()).to_numpy()
    train=prior.filter(clean)
    fit_anchor=anchor_scores(past[clean],train['feed_size'].to_numpy())
    eval_anchor=anchor_scores(current,held['feed_size'].to_numpy())
    scores={'current':current}
    for a,pred in arms.items():
        w=calibrate(train['feed_id'].to_numpy(),train['target'].to_numpy(),fit_anchor,pred[before][clean])
        report['training'][a]['calibration']=w.tolist()
        f,i=held['feed_id'].to_numpy(),held['item_id'].to_numpy()
        scores[a]=ordinal(f,i,w[0]*eval_anchor+w[1]*pred[~before])
        scores['direct_'+a]=ordinal(f,i,pred[~before])
    scorer=official_scorer()
    for name,mask in [('early',held['timestamp'].to_numpy()<=TUNE_END),('late',held['timestamp'].to_numpy()>TUNE_END)]:
        frame=held.filter(mask)
        full={}
        for k,ranks in scores.items():
            full[k]=ndcg(frame,ranks[mask])
            off=scorer(frame.select('feed_id','target').with_columns(pl.Series('score',ranks[mask],dtype=pl.Float32)))
            np.testing.assert_allclose(off['ndcg'],full[k].mean(),atol=1e-12,rtol=0)
        diff=full['select']-full['current']
        report[name]={'feeds':len(diff),'ndcg':{k:float(v.mean()) for k,v in full.items()},
            'vs_current':float(diff.mean()),'vs_ctrl':float((full['select']-full['ctrl']).mean()),
            'improved':int((diff>1e-12).sum()),'degraded':int((diff < -1e-12).sum())}
    (HERE/'transfer.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    main()
