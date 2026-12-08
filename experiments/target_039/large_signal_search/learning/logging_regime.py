"""Can independently observed feeds from the same buyer or time window reveal randomized logging?"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parents[2] / 'position_permutation'
HERE = Path(__file__).resolve().parent
META = Path('/tmp/avito-regime-signature-20261120.parquet')
CUTOFF_DAY = 20710
FEATURES = ['size','maximum','n_cat','dominant','cat_share','h_len','h_event','h_source','q1','q2','q3','q4','q5','hutc','added','anon','last_gap','width_gap']
SCORES = ['feed_id','user_id','timestamp','size','central80','observed_pit','rho']


def load():
    if META.exists():
        return pl.read_parquet(META)
    old = pl.read_parquet(BASE/'per_feed.parquet').select(SCORES).with_columns(pl.lit(False).alias('added'))
    extra = pl.read_parquet(BASE/'expand120/roster.parquet').filter('added_shard').select(SCORES).with_columns(pl.lit(True).alias('added'))
    roster=pl.concat([old,extra])
    assert roster['feed_id'].n_unique()==len(roster)
    mapping=json.loads(Path('/tmp/avito-expand120-20261120/raw-inventory.json').read_text())
    meta=[]
    for path in mapping.values():
        df=pl.scan_parquet(path).select('feed_id',
            pl.col('pos').list.max().alias('maximum'),
            (pl.col('pos').list.max()-pl.col('pos').list.eval(pl.element().sort(descending=True).get(1,null_on_oob=True)).list.first()).alias('last_gap'),
            pl.col('category_id').list.n_unique().alias('n_cat'),
            pl.col('category_id').list.eval(pl.element().mode().min()).list.first().fill_null(0).alias('dominant'),
            (pl.col('category_id').list.eval(pl.element().value_counts(sort=True)).list.first().struct.field('count')/pl.col('category_id').list.len()).alias('cat_share'),
            pl.col('history__event_type').list.len().alias('h_len'),
            pl.col('history__event_type').list.first().fill_null(0).alias('h_event'),
            pl.col('history__event_source').list.first().fill_null(0).alias('h_source'),
            *[pl.col(f'f{i}').list.mean().alias(f'q{i}') for i in range(1,6)]).collect()
        meta.append(df)
    d=roster.join(pl.concat(meta),on='feed_id',how='left',validate='1:1').with_columns(
        (pl.col('timestamp')//86400).alias('day'),
        ((pl.col('timestamp')//3600)%24).alias('hutc'),
        (pl.col('user_id')==0).alias('anon'),(1+pl.col('maximum').cast(pl.Int32)-pl.col('size').cast(pl.Int32)).alias('width_gap'),
        pl.when(pl.col('user_id')>0).then(pl.col('user_id').cast(pl.Int64)).otherwise(-pl.col('feed_id').cast(pl.Int64)-1).alias('identity'))
    assert d['maximum'].null_count()==0
    d.sort('feed_id').write_parquet(META)
    return d.sort('feed_id')


def nuisance(d):
    split=d['identity'].hash(seed=731).to_numpy()%2
    train_time=d['day'].to_numpy()<=CUTOFF_DAY
    X=d.select(FEATURES).to_numpy()
    p=np.zeros(len(d))
    for fold in (0,1):
        use=(split!=fold)&train_time
        model=lgb.train(dict(objective='binary',num_threads=3,num_leaves=31,learning_rate=.05,min_data_in_leaf=150,
            deterministic=True,force_col_wise=True,verbosity=-1),lgb.Dataset(X[use],label=d['central80'].to_numpy()[use],
            feature_name=FEATURES,categorical_feature=['dominant','h_event','h_source']),num_boost_round=90)
        p[split==fold]=model.predict(X[split==fold],num_threads=3)
    return d.with_columns(pl.Series('base_p',p),pl.Series('fold',split.astype(np.int8)),
        pl.Series('resid',d['central80'].to_numpy().astype(float)-p))


def auc(y, s):
    n=y.sum()
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def delta_study(d, column):
    early=d['day'].to_numpy()<=CUTOFF_DAY
    x=d[column].to_numpy()
    baselogit=logit(np.clip(d['base_p'].to_numpy(),1e-5,1-1e-5))
    y=d['central80'].to_numpy()
    def loss(z, truth):
        return (np.logaddexp(0,z) - z*truth).mean()
    coef=minimize_scalar(lambda a: loss(baselogit[early]+a*x[early], y[early])+1e-5*a*a,
                         bounds=(-5,5),method='bounded').x
    z=baselogit[~early]; y=y[~early]; x=x[~early]
    return dict(train=int(early.sum()),held=len(y),alpha=float(coef),auc_base=auc(y,z),
                auc_aug=auc(y,z+coef*x),logloss_delta=float(loss(z+coef*x,y)-loss(z,y)),
                weak_fraction=float(y.mean()),mean_observed_minus_expected=float((y-expit(z)).mean()))


def user_pairs(d):
    known=d.filter(pl.col('user_id')>0).sort('user_id','timestamp','feed_id')
    prior=known.select('user_id','day','timestamp','feed_id','size','dominant','maximum','resid','central80')
    pairs=(known.join_asof(prior,on='day',by='user_id',suffix='_prior',allow_exact_matches=False,
            check_sortedness=False).drop_nulls('feed_id_prior').group_by('user_id').last().sort('feed_id'))
    assert (pairs['timestamp']>pairs['timestamp_prior']).all() and (pairs['feed_id']!=pairs['feed_id_prior']).all()
    def analyze(part):
        blocks=part.select((pl.col('day')<=CUTOFF_DAY).alias('fit'),(pl.col('size_prior')//25).clip(0,12).alias('sb'),
                  (pl.col('size')//25).clip(0,12).alias('tb'),(pl.col('maximum_prior')>=30).alias('r'),
                  pl.col('dominant_prior')).hash_rows().to_numpy()
        order=np.argsort(blocks,kind='stable')
        source=np.lexsort((np.random.default_rng(488).random(len(part)),blocks))
        perm=np.empty(len(part))
        perm[order]=part['resid_prior'].to_numpy()[source]
        part=part.with_columns(pl.Series('permuted',perm))
        late=part.filter(pl.col('day')>CUTOFF_DAY)
        return {'real':delta_study(part,'resid_prior'),'same_domain_other_buyer':delta_study(part,'permuted'),
                'same_domain_permutation_actual_reassigned':int((order!=source).sum()),
                'held_by_prior':late.group_by('central80_prior').agg(pl.len().alias('n'),pl.col('central80').mean().alias('current_pass'),
                    pl.col('base_p').mean(),pl.col('resid').mean()).sort('central80_prior').to_dicts()}
    return {'all':analyze(pairs),'long_donor_to_short':analyze(pairs.filter((pl.col('size_prior')>=120)&(pl.col('size')<=50))),
           'eligible_known_feeds':len(known),'cross_day_unique_buyers':len(pairs)}


def clock(d):
    result={}
    for seconds,lag in [(128,0),(600,1)]:
        a=d.with_columns((pl.col('timestamp')//seconds).alias('bin'))
        peers=a.group_by('bin','fold').agg(pl.col('resid').mean().alias('other_resid'),pl.len().alias('donors'))
        peers=peers.with_columns((pl.col('bin')+lag).alias('bin'),(1-pl.col('fold')).cast(pl.Int8).alias('fold'))
        a=a.join(peers,on=['bin','fold'],how='inner',validate='m:1').filter(pl.col('donors')>=3)
        # Validation and training occupy disjoint days; the only support of a false
        # pairing is sharing a similar UTC time and average nuisance-model risk.
        b=a.select('day','hutc','fold',(pl.col('base_p')*10).cast(pl.Int32).alias('risk')).hash_rows().to_numpy()
        src=np.lexsort((np.random.default_rng(990).random(len(a)),b)); order=np.argsort(b,kind='stable')
        placebo=np.empty(len(a)); placebo[order]=a['other_resid'].to_numpy()[src]
        a=a.with_columns(pl.Series('permuted',placebo))
        result[f'{seconds}s_lag{lag}']={'true':delta_study(a,'other_resid'),'control':delta_study(a,'permuted')}
    return result


def main():
    raw=load()
    d=nuisance(raw)
    result={'raw_feeds':len(d),'first_holdout_day_utc':CUTOFF_DAY+1,'buyer':user_pairs(d),'time':clock(d)}
    (HERE/'regime_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    main()
