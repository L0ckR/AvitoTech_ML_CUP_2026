"""Learn a choice teacher at the logged terminal slot and transfer it to randomized slates."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, PREPARED, SEEDS, TUNE_END
from experiments.target_039.position_permutation.mid_refit.evaluate import reference


HERE = Path(__file__).resolve().parent
INVENTORY = Path('/tmp/avito-expand120-20261120/feature-inventory.json')
CACHE = Path('/tmp/avito-20261120-terminal-rows.parquet')
CUT = 1789592448


def terminal_rows(val):
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    paths = json.loads(INVENTORY.read_text())
    known = val.filter(pl.col('user_id') > 0)['user_id'].unique()
    parts = []
    raw = json.loads(INVENTORY.with_name('raw-inventory.json').read_text())
    for name, path in paths.items():
        part = (pl.scan_parquet(path).filter(~pl.col('user_id').is_in(known.implode()))
                .with_columns(pl.col('pos').max().over('feed_id').alias('maximum'))
                .filter(pl.col('pos') == pl.col('maximum') - 2 * (pl.col('maximum') < 30).cast(pl.Int16))
                .collect())
        # Omit ambiguous duplicate terminal slots rather than weighting these feeds twice.
        part = part.filter(pl.len().over('feed_id') == 1)
        if 'target' not in part.columns:
            keys = ['feed_id', 'item_id', 'pos']
            targets = (pl.scan_parquet(raw[name]).filter(pl.col('feed_id').is_in(part['feed_id'].implode()))
                       .select(*keys, 'target').explode('item_id','pos','target')
                       .join(part.select(keys).lazy(),on=keys,how='semi').collect())
            part = part.join(targets,on=keys,how='left',validate='1:1')
            assert part['target'].null_count()==0
        parts.append(part.select(sorted(part.columns)))
    frame = pl.concat(parts).sort('feed_id')
    assert frame['feed_id'].n_unique() == len(frame)
    frame.write_parquet(CACHE)
    return frame


def auc(y, s):
    n = int(y.sum())
    return float((rankdata(s)[y.astype(bool)].sum() - n * (n+1)/2) / (n*(len(y)-n)))


def shuffled(train):
    y = train['target'].to_numpy().copy()
    blocks = train.select(pl.col('category_id'), pl.col('timestamp')//86400,
        (pl.col('maximum') >= 30).alias('regime'),
        (pl.col('maximum')//5).clip(0,60).alias('position_band'),
        (pl.col('feed_size')//8).clip(0,50).alias('size_band')).hash_rows().to_numpy()
    rng = np.random.default_rng(666)
    ix = np.lexsort((rng.random(len(y)), blocks))
    sorted_rows = np.argsort(blocks, kind='stable')
    out = np.empty_like(y)
    out[sorted_rows] = y[ix]
    return out


def anchor_scores(ranks, size):
    q = (ranks.astype(float) - .5) / size
    return np.log(q) - np.log1p(-q)


def calibrate(feed, y, anchor, teacher):
    starts = np.r_[0, np.flatnonzero(np.diff(feed))+1]
    sizes = np.diff(np.r_[starts, len(y)])
    target = y / np.repeat(np.add.reduceat(y, starts), sizes)
    matrix = np.column_stack([anchor,teacher]).astype(float)
    def objective(w):
        z = matrix @ w
        ex = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), sizes))
        prob = ex / np.repeat(np.add.reduceat(ex,starts), sizes)
        value = -float(target @ np.log(np.maximum(prob, 1e-100))) / len(starts)
        gradient = matrix.T @ (prob - target) / len(starts)
        return value + 1e-4 * (w[1]**2), gradient + [0,2e-4*w[1]]
    fit = minimize(objective,[.6,0.],jac=True,method='L-BFGS-B',bounds=[(.02,4.),(-2.,2.)])
    assert fit.success
    return fit.x


def ndcg(frame, scores):
    return per_feed_ndcg(frame['feed_id'].to_numpy(), frame['target'].to_numpy(), scores)[1]


def main():
    vals = pl.read_parquet(sorted((PREPARED/'val').glob('*.parquet'))).sort(KEYS)
    rows=terminal_rows(vals)
    check=rows.filter((pl.col('timestamp')>=CUT)&((pl.col('user_id')%5==0)|(pl.col('user_id')==0)))
    check_known=check.filter(pl.col('user_id')>0)['user_id'].unique()
    train=rows.filter((pl.col('timestamp')<CUT)&(~pl.col('user_id').is_in(check_known.implode())))
    assert train['timestamp'].max()<check['timestamp'].min()<vals['timestamp'].min()
    feats=[c for c in vals.columns if c not in ('timestamp','target','user_id','feed_id','item_id')]
    y=train['target'].to_numpy()
    report={'production':dict(shards=128,rows=len(rows),fit=len(train),fit_positives=int(y.sum()),holdout=len(check),forecasts={})}
    predictions={}
    for arm,labels in (('real',y),('permuted',shuffled(train))):
        model=lgb.train(dict(objective='binary',learning_rate=.06,num_leaves=31,min_data_in_leaf=100,
               lambda_l2=4,num_threads=3,verbosity=-1,deterministic=True,force_col_wise=True,seed=666),
               lgb.Dataset(train.select(feats).to_numpy(),label=labels,feature_name=feats,categorical_feature=['category_id']),
               num_boost_round=160)
        pred=model.predict(check.select(feats).to_numpy(),num_threads=3)
        truth=check['target'].to_numpy()
        report['production']['forecasts'][arm] = {'auc':auc(truth,pred),
             'logloss':float(np.mean(-truth*np.log(pred)-(1-truth)*np.log1p(-pred)))}
        predictions[arm]=model.predict(vals.select(feats).to_numpy(),num_threads=3,raw_score=True)
    raw,meta,_,current,_,_,_=reference()
    held=vals.filter(pl.col('timestamp')>FIT_END)
    assert held.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    prior_val_users=held.filter(pl.col('user_id')>0)['user_id'].unique()
    is_fit=(vals['timestamp']<=FIT_END).to_numpy()
    early=vals.filter(is_fit)
    eligible=~early['user_id'].is_in(prior_val_users.implode()).to_numpy()
    feed,item=early['feed_id'].to_numpy(), early['item_id'].to_numpy()
    seed_rank=[]
    for seed in SEEDS:
        f=pl.read_parquet(OOF/f'oof_nn_seed-{seed}.parquet').sort(KEYS)
        assert early.select(*KEYS,'target').equals(f.select(*KEYS,'target'))
        seed_rank.append(ordinal(feed,item,f['score'].to_numpy()))
    oof=ordinal(feed,item,np.mean(seed_rank,axis=0))
    fit=early.filter(eligible)
    all_scores={'incumbent':current}
    report['fit']={'n_feeds':fit['feed_id'].n_unique(),'n_candidates':len(fit),'parameters':{}}
    for arm,pred in predictions.items():
        ft=pred[is_fit][eligible]
        ev=pred[~is_fit]
        ranks=oof[eligible]
        afit=anchor_scores(ranks,fit['feed_size'].to_numpy())
        aev=anchor_scores(current,held['feed_size'].to_numpy())
        score=np.zeros(len(held),dtype=float)
        params={}
        for band,lo,hi in [('short',1,50),('mid',51,119),('long',120,10**7)]:
            mask=fit['feed_size'].is_between(lo,hi).to_numpy()
            scope=held['feed_size'].is_between(lo,hi).to_numpy()
            w=calibrate(fit['feed_id'].to_numpy()[mask],fit['target'].to_numpy()[mask],afit[mask],ft[mask])
            score[scope]=w[0]*aev[scope]+w[1]*ev[scope]
            params[band]=w.tolist()
        report['fit']['parameters'][arm]=params
        all_scores[arm]=ordinal(held['feed_id'].to_numpy(),held['item_id'].to_numpy(),score)
        all_scores['direct_'+arm]=ordinal(held['feed_id'].to_numpy(),held['item_id'].to_numpy(),ev)
    report['waves']={}
    for early,flag in [('early',True),('late',False)]:
        use=(held['timestamp'].to_numpy()<=TUNE_END)==flag
        wave=held.filter(use)
        scores={k:ndcg(wave,v[use]) for k,v in all_scores.items()}
        from experiments.target_039.position_permutation.refit.evaluate import official_scorer
        official=official_scorer()
        for k,value in all_scores.items():
            actual=official(wave.select('feed_id','target').with_columns(pl.Series('score',value[use],dtype=pl.Float32)))
            np.testing.assert_allclose(actual['ndcg'],scores[k].mean(),atol=1e-12,rtol=0)
        delta=scores['real']-scores['incumbent']
        report['waves'][early]={'n_feeds':len(delta),'n_candidates':len(wave),'ndcg':{k:float(v.mean()) for k,v in scores.items()},
                                'real_minus_current':float(delta.mean()), 'real_minus_permuted':float((scores['real']-scores['permuted']).mean()),
                                'better':int((delta>1e-14).sum()),'worse':int((delta< -1e-14).sum())}
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    main()
