"""Locked full-list LambdaRank residual and direct evaluations of reconstructed numerical signals."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, SEEDS, TUNE_END
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.target_039.position_permutation.refit.evaluate import official_scorer
from experiments.target_039.large_signal_search.market.graph import RAW_VAL

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-factor-signatures')
BASE = WORK/'official_eval.npz'
NUMERIC = [f'f{i}' for i in range(1,6)]
PARAMS = dict(objective='lambdarank',lambdarank_norm=True, learning_rate=.035,num_leaves=15,
              min_data_in_leaf=180,lambda_l2=6.,max_bin=63,deterministic=True, force_col_wise=True,
              num_threads=4,verbosity=-1,seed=666)
ROUNDS = 100


def groups(feed):
    return np.diff(np.r_[0,np.flatnonzero(np.diff(feed))+1,len(feed)])


def prepare():
    val=(pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select(*KEYS,'target','timestamp','user_id',*NUMERIC)
         .explode('item_id','target',*NUMERIC).sort(KEYS).collect())
    raw=val.select(NUMERIC).to_numpy().astype(np.float32)
    clean=val.with_columns(pl.col(NUMERIC).fill_nan(None))
    percent=clean.select([(pl.col(k).rank('average').over('feed_id')-.5)/pl.len().over('feed_id') for k in NUMERIC]).to_numpy().astype(np.float32)
    feed,item,y,t,user=(val[c].to_numpy() for c in ('feed_id','item_id','target','timestamp','user_id'))
    sizes=groups(feed)
    assert np.all(sizes>0) and np.unique(feed).size==len(sizes)
    assert np.all((feed[1:]!=feed[:-1]) | (item[1:]>item[:-1]))
    before=t<=FIT_END
    held=~before
    fit=before & ((user==0)|~np.isin(user, np.unique(user[held & (user>0)])))
    assert (len(np.unique(feed[fit])),len(np.unique(feed[held & (t<=TUNE_END)])),
            len(np.unique(feed[t>TUNE_END])))==(7533,2069,4811)
    prior=val.filter(before).select(*KEYS,'target')
    ranks=[]
    for seed in SEEDS:
        ref=pl.read_parquet(OOF/f'oof_nn_seed-{seed}.parquet').sort(KEYS)
        assert ref.select(*KEYS,'target').equals(prior.cast(ref.select(*KEYS,'target').schema))
        ranks.append(ordinal(feed[before],item[before],ref['score'].to_numpy()))
    stored,_,_,incumbent,_,_,_=reference()
    assert val.filter(held).select(*KEYS,'target').equals(stored.select(*KEYS,'target').cast(val.select(*KEYS,'target').schema))
    assert np.array_equal(t[held]<=TUNE_END,stored['tuning'].to_numpy())
    ranks_all=np.empty(len(feed),np.float32)
    ranks_all[before]=ordinal(feed[before],item[before],np.mean(ranks,axis=0))
    ranks_all[held]=incumbent
    size=np.repeat(sizes,sizes)
    q=(ranks_all.astype(float)-.5)/size
    assert ((q>0)&(q<1)).all()
    anchor=(.45*(np.log(q)-np.log1p(-q))).astype(np.float32)
    WORK.mkdir(exist_ok=True)
    np.savez(BASE,feed=feed,item=item,y=y,t=t,raw=raw,percentile=percent,fit=fit,
             held=held,size=size.astype(np.float32),ranks=ranks_all,anchor=anchor)
    print('Archived ranks, candidate keys, labels and independent evaluation masks reconstructed.',flush=True)


def train_predict(features, base, residual):
    fit,held=base['fit'],base['held']
    feed=base['feed'][fit]
    sz=groups(feed)
    init=base['anchor'] if residual else None
    model=lgb.train(dict(PARAMS,lambdarank_truncation_level=int(base['size'].max())+1),
                    lgb.Dataset(features[fit],label=base['y'][fit],group=sz,init_score=init[fit] if residual else None),
                    num_boost_round=ROUNDS)
    raw=model.predict(features[held],raw_score=True,num_threads=4)
    if residual:
        raw += init[held]
    return ordinal(base['feed'][held],base['item'][held],raw)


def evaluate(base, signals):
    for c,b in [('feed','feed'),('item','item'),('target','y')]:
        np.testing.assert_array_equal(signals[c],base[b])
    raw=signals['raw']
    np.testing.assert_allclose(raw,base['raw'],atol=1e-6,rtol=1e-6,equal_nan=True)
    own,donor,coverage=(signals[k] for k in ('real','donor','coverage'))
    assert own.shape==donor.shape and own.ndim==2 and own.shape[0]==len(raw) and own.shape[1]>0
    assert coverage.shape==(len(raw),)
    assert all(not np.isinf(x).any() for x in (own,donor,coverage,raw))
    # Raw controls include within-feed ranks for every source field.
    numeric=np.column_stack((raw,base['percentile'],base['size'],coverage)).astype(np.float32)
    anchor=base['anchor']
    held=base['held']
    scores={'incumbent':base['ranks'][held]}
    for residual in [True,False]:
        for source in ['raw','real','donor']:
            if source=='raw':
                f=np.column_stack((numeric,anchor)) if residual else numeric
            else:
                factors=own if source=='real' else donor
                f=np.column_stack((numeric,anchor,factors)) if residual else np.column_stack((coverage,factors))
            name=('residual_' if residual else 'direct_')+source
            scores[name]=train_predict(f.astype(np.float32,copy=False),base,residual)
            print('Scored',name,flush=True)
    f,i,y,t,size=(base[k][held] for k in ('feed','item','y','t','size'))
    frame=pl.DataFrame({'feed_id':f,'target':y})
    judge=official_scorer()
    comparisons=[('residual_real','incumbent'),('residual_real','residual_raw'),('residual_real','residual_donor'),
                 ('direct_real','direct_raw'),('direct_real','direct_donor')]
    out={'fitted_slates':len(np.unique(base['feed'][base['fit']])), 'factor_columns':own.shape[1],
         'configuration':{'rounds':ROUNDS,'params':PARAMS,'truncation_level':int(base['size'].max())+1},
         'shuffle_identical_feature_fraction':float(np.mean(np.all((own==donor)|(np.isnan(own)&np.isnan(donor)),axis=1)))}
    for name,ix in [('early',t<=TUNE_END),('late',t>TUNE_END)]:
        wave=frame.filter(ix)
        feed=f[ix]
        vals={}
        for k,s in scores.items():
            ids,v=per_feed_ndcg(feed,y[ix],s[ix])
            check=judge(wave.with_columns(pl.Series('score',s[ix],dtype=pl.Float32)))
            assert check['groups']==len(ids) and check['independent_numpy_check']=='passed'
            np.testing.assert_allclose(check['ndcg'],v.mean(),atol=1e-12,rtol=0)
            vals[k]=v
        out[name]={'feeds':len(ids),'candidates':int(ix.sum()),'ndcg':{},'comparisons':{}}
        for k,v in vals.items():
            delta=v-vals['incumbent']
            out[name]['ndcg'][k]={'mean':float(v.mean()),'higher':int((delta>1e-12).sum()),
                                 'lower':int((delta< -1e-12).sum()),
                                 'top1_changed':int(((scores[k][ix]==size[ix])&(scores['incumbent'][ix]!=size[ix])).sum())}
        for cand,ref in comparisons:
            diff=vals[cand]-vals[ref]
            out[name]['comparisons'][f'{cand}_minus_{ref}']={'delta':float(diff.mean()),'improved':int((diff>1e-12).sum()),
                        'degraded':int((diff< -1e-12).sum())}
    (HERE/'scores.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare or not BASE.exists():
        prepare()
    if not args.prepare:
        with np.load(BASE) as ref, np.load(WORK/'validation.npz') as features:
            result=evaluate(dict(ref),dict(features))
        for wave in ['early','late']:
            print(wave,result[wave]['comparisons'],flush=True)
