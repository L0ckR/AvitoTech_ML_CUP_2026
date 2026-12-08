"""Fit a compact forecast of real subsequent user-vector change on past snapshots."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

INVENTORY = Path('/tmp/avito-hindsight-expanded-039/inventory.json')
ITEMS = Path('/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings')
CUT = int(datetime(2026, 9, 13, tzinfo=timezone.utc).timestamp())
HIST = 'history__item_id__embedding_idx'
SEED = 666


def unit(arr):
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, norm, out=np.zeros_like(arr), where=norm>0)


def tangent(direction, reference):
    return direction - np.sum(direction*reference, axis=-1, keepdims=True)*reference


def features(user, idx, storage):
    u = unit(np.asarray(user, dtype=np.float32))
    idx = np.asarray(idx, dtype=int)
    if ((idx < -1) | (idx >= len(storage))).any():
        raise ValueError('Unexpected history embedding index')
    if len(idx) != 40 or not u.any():
        return None
    history = np.zeros((40, storage.shape[1]),dtype=np.float32)
    history[idx>=0] = unit(storage[idx[idx>=0]].astype(np.float32))
    spans = [history[:8], history[8:32], history[32:40]]
    if min((np.linalg.norm(block,axis=1)>0).sum() for block in spans) < 4:
        return None
    centers = [unit(block.mean(axis=0)) for block in spans]
    recent = unit(tangent(centers[0],u))
    if not recent.any():
        return None
    return u, recent, np.concatenate([u,*centers])


def source_pairs(workdir):
    mem = json.loads((ITEMS/'data.meta').read_text())
    storage = np.memmap(ITEMS/'data.memmap',mode='r',dtype=mem['dtype'],shape=tuple(mem['shape']),order=mem['order'])
    roster = pl.read_parquet(workdir/'1d-members.parquet')
    noncrossing = roster.filter((pl.col('prior_ts') >= CUT) | (pl.col('later_ts') < CUT))
    # Pick the first complete-time pair before reading any user or item vectors.
    roster = (noncrossing.sort('prior_ts','prior_feed','later_feed')
              .unique('user_id',keep='first',maintain_order=True).sort('prior_ts','prior_feed'))
    ids = np.unique(np.r_[roster['prior_feed'].to_numpy(),roster['later_feed'].to_numpy()])
    paths = [Path(obj['path']) for obj in json.loads(INVENTORY.read_text()).values()]
    columns = ('feed_id','user_id','timestamp','user_embedding')
    source = pl.concat([
        pl.scan_parquet(path).filter(pl.col('feed_id').is_in(ids.tolist()))
        .select(*columns,pl.col(HIST).list.head(40)).collect() for path in paths
    ])
    if len(source)!=len(ids) or source['feed_id'].n_unique()!=len(ids):
        raise ValueError('Incomplete production snapshot set')
    by_feed = {row['feed_id']:row for row in source.iter_rows(named=True)}
    x, y, before, baselines, ages, norms, users, fit = [],[],[],[],[],[],[],[]
    for row in roster.iter_rows(named=True):
        prior, later = by_feed[row['prior_feed']], by_feed[row['later_feed']]
        if not (prior['user_id']==later['user_id']==row['user_id'] and
                prior['timestamp']==row['prior_ts']<later['timestamp']==row['later_ts']):
            raise ValueError('Snapshot provenance failed')
        input_features=features(prior['user_embedding'],prior[HIST],storage)
        target = unit(np.asarray(later['user_embedding'],dtype=np.float32))
        if input_features is None or not target.any():
            continue
        reference, baseline, input_value = input_features
        response = tangent(target,reference)
        shift=np.linalg.norm(response)
        if shift < 1e-6:
            continue
        x.append(input_value); y.append(response/shift); before.append(reference); baselines.append(baseline)
        ages.append(later['timestamp']-prior['timestamp']); norms.append(shift); users.append(row['user_id'])
        fit.append(later['timestamp']<CUT)
    inputs={k:np.asarray(v) for k,v in zip(
        ('x','target','reference','baseline','seconds','displacement','users','fit'),
        (x,y,before,baselines,ages,norms,users,fit)
    )}
    assert len(set(inputs['users']))==len(inputs['users'])
    return inputs, {'candidate_non_crossing_pairs':len(noncrossing),'distinct_user_pairs_before_vector_requirements':len(roster)}


def shuffled_targets(v, seconds, size):
    rng=np.random.default_rng(SEED)
    bins=np.searchsorted([3600,10800,21600,43200],seconds)*4+np.searchsorted([.12,.28,.45],size)
    matched=np.arange(len(v))
    for b in np.unique(bins):
        ix = rng.permutation(np.flatnonzero(bins==b))
        matched[ix] = np.roll(ix,1)
    return v[matched], int(np.sum(matched != np.arange(len(v))))


def comparisons(values, mask):
    rng=np.random.default_rng(20261117)
    out={'count':int(mask.sum()),'cosines':{k:float(v[mask].mean()) for k,v in values.items()}}
    out['paired']={}
    for a,b in [('learned','recent_centroid'),('learned','shuffled'),('shuffled','recent_centroid')]:
        delta=(values[a]-values[b])[mask]
        sample=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
        out['paired'][f'{a}_vs_{b}']={'delta_cosine':float(delta.mean()),'ci95':np.quantile(sample,[.025,.975]).tolist()}
    return out


def run(workdir):
    started=time.monotonic()
    data, coverage=source_pairs(workdir)
    x, y, mask, h, u = (data[k].astype(np.float64) for k in ('x','target','fit','baseline','reference'))
    train=mask.astype(bool)
    if not (100 < train.sum() < len(x)-100):
        raise ValueError('Too few independent user updates for the fixed comparison')
    mean=x[train].mean(0)
    center=x-mean
    _,axes=np.linalg.eigh(center[train].T@center[train])
    basis=axes[:,-32:]
    inputs=center@basis
    scales=np.maximum(.01,inputs[train].std(0))
    inputs/=scales
    model_design=np.column_stack([inputs,np.ones(len(inputs))])
    fit_features=model_design[train]
    covariance=fit_features.T@fit_features+64*np.eye(fit_features.shape[1])
    covariance[-1,-1]-=64
    alpha=float((h[train]*y[train]).sum(axis=1).mean())
    residual=(y-alpha*h)[train]
    placebo, n_permuted=shuffled_targets(residual,data['seconds'][train],data['displacement'][train])
    weight={name:np.linalg.solve(covariance,fit_features.T@labels)
            for name,labels in [('learned',residual),('shuffled',placebo)]}
    choices={'recent_centroid':h,**{name:unit(tangent(alpha*h+model_design@coef,u)) for name,coef in weight.items()}}
    score={name:np.sum(v*y,axis=1) for name,v in choices.items()}
    result={
        **coverage, 'fit_users':int(train.sum()),'heldout_users':int((~train).sum()),'permuted_targets':n_permuted,
        'alpha':alpha,'PCA_components':32,'ridge_lambda':64,
        'fit_elapsed_quantiles_s':np.quantile(data['seconds'][train],[.1,.5,.9]).tolist(),
        'held_elapsed_quantiles_s':np.quantile(data['seconds'][~train],[.1,.5,.9]).tolist(),
        'heldout_all':comparisons(score,~train),'heldout_one_hour':comparisons(score,(~train)&(data['seconds']<=3600)),
        'wall_seconds':time.monotonic()-started,
    }
    np.savez(workdir/'regression-model.npz',mean=mean,basis=basis,scale=scales,alpha=alpha,**weight)
    (workdir/'regression.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    run(parser.parse_args().workdir)
