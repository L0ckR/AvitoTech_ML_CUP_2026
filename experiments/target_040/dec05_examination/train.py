"""Fit three click observation models on the same density-selected production feeds."""
import json

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit, logit
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..dec04_ensemble.mixer import HOST
from ..dec04_exposure import fit
from ..dec04_native.train import POS_EDGES, SIZE_EDGES, DIST_EDGES
from ..dec04_shift import sample

OUT = HOST / 'dec05_examination'
ARMS = ('additive', 'multiplicative', 'terminal_mixture')
ROUNDS = (40, 90, 150)


def nuisance(sizes, position, clicks, fold, random_prob):
    """Estimate a reference CTR from the other buyers at the same logged slot and ending."""
    group = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum(sizes) - sizes
    end = np.maximum.reduceat(position, starts)
    shape = (2, len(POS_EDGES)+1, len(DIST_EDGES)+1, len(SIZE_EDGES)+1)
    index = np.ravel_multi_index((
        (end[group] >= 30).astype('i4'), np.digitize(position, POS_EDGES, right=True),
        np.digitize(end[group]-position, DIST_EDGES, right=True),
        np.digitize(sizes[group], SIZE_EDGES, right=True)), shape)
    estimate = np.empty(len(clicks), 'f4')
    for k in (0, 1):
        used = fold[group] != k
        weight = (.01 + random_prob[group[used]]**3)
        cnt = np.bincount(index[used], weights=weight, minlength=np.prod(shape)).reshape(shape)
        hit = np.bincount(index[used], weights=weight*clicks[used], minlength=np.prod(shape)).reshape(shape)
        parent = (hit.sum(-1, keepdims=True)+.5)/(cnt.sum(-1, keepdims=True)+20.)
        rate = (hit+40.*parent)/(cnt+40.)
        estimate[~used] = rate.ravel()[index[~used]]
    return estimate.clip(.0003, .95)


def likelihood(arm, rate, target):
    if arm == 'additive':
        offset = logit(rate)
        def loss(raw, data):
            mu = expit(offset+raw.astype('f4'))
            return mu-target, (mu*(1-mu)).clip(1.e-6)
        return loss
    # At raw=0 each model recovers the same observed CTR. High terminal CTR may
    # arise from a forced endpoint event, independently of intrinsic relevance.
    ref = .95 if arm == 'multiplicative' else .10
    amplitude = np.minimum(rate/ref, (1-rate)/(1-ref))
    background = rate-amplitude*ref
    def loss(raw, data):
        rel = expit(logit(ref) + raw.astype('f4'))
        mu = (background+amplitude*rel).clip(1.e-7, 1.-1.e-7)
        slope = amplitude*rel*(1-rel)
        invvar = 1./(mu*(1-mu))
        return slope*(mu-target)*invvar, (slope*slope*invvar).clip(1.e-6)
    return loss


def fit_models():
    with np.load(sample.OUT/'arms.npz') as data:
        ids = data['density']
    with np.load(sample.OUT/'train/roster.npz') as data:
        all_sizes = np.diff(data['starts'])
        keep = np.isin(data['ids'], ids)
        np.testing.assert_array_equal(data['ids'][keep], ids)
        row = np.repeat(keep, all_sizes)
        sizes, prob = all_sizes[keep], data['p'][keep]
        position, clicks = data['positions'][row].astype('i4'), data['labels'][row].astype('f4')
    table = pl.read_parquet(fit.FLAT/'train/feeds.parquet', columns=['user_id','feed_id'])
    buyers, feeds = [table[k].to_numpy()[ids] for k in ('user_id','feed_id')]
    fold = np.where(buyers > 0, buyers, -1-feeds.astype('i8')) % 2
    rate = nuisance(sizes, position, clicks, fold, prob)
    info = json.loads((sample.OUT/'train/info.json').read_text())
    x = fit.prepare_x(np.load(sample.OUT/'train/x.npy', mmap_mode='r'), info, row)
    ds = lgb.Dataset(x, label=clicks, feature_name=info['features'])
    for arm in ARMS:
        dest = OUT/f'{arm}.lgb'
        if dest.exists():
            continue
        params = dict(num_leaves=45, max_bin=95, min_data_in_leaf=140, learning_rate=.055,
                      lambda_l2=4., num_threads=2, seed=4837, force_col_wise=True, verbosity=-1)
        params['objective'] = likelihood(arm, rate, clicks)
        # Compare observation models at the same initial change in intrinsic
        # log odds; limit individual tree steps in rarely observed strata.
        params['max_delta_step'] = 2.
        print('training', arm, len(sizes), len(x), flush=True)
        model = lgb.train(params, ds, num_boost_round=max(ROUNDS))
        tmp = dest.with_suffix('.partial')
        model.save_model(tmp)
        tmp.replace(dest)
    return dict(train_feeds=len(ids), source_candidates=len(clicks), clicks=int(clicks.sum()),
                fidx_sha256=sample.fp(ids), folds=np.bincount(fold).tolist(),
                slot_rate_quantiles=np.quantile(rate, [0,.5,.9,.99,1]).tolist())


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    record = fit_models()
    models = {arm:lgb.Booster(model_file=str(OUT/f'{arm}.lgb')) for arm in ARMS}
    chosen = {}
    for split in ('val', 'test'):
        x, info, roster = fit.matrix(split)
        x = fit.prepare_x(x, info)
        if split == 'val':
            sizes = np.diff(roster['starts'])
            t = pl.read_parquet(fit.FLAT/'val/feeds.parquet', columns=['timestamp'])['timestamp'].to_numpy()
            keep = (t > validation.FIT_END) & (t <= validation.TUNE_END)
            n = sizes[keep]
            row = np.repeat(keep, sizes)
            small, y = x[row], roster['labels'][row]
        for arm, model in models.items():
            if split == 'val':
                early = {i:float(ndcg_per_feed(model.predict(small, num_iteration=i, num_threads=2),
                                                y, n.cumsum()-n, n).mean()) for i in ROUNDS}
                chosen[arm] = max(early, key=early.get)
                record[arm] = dict(early=early, rounds=chosen[arm])
            score = model.predict(x, num_iteration=chosen[arm], num_threads=2).astype('f4')
            if not np.isfinite(score).all():
                raise ValueError(f'Invalid scores for {arm} on {split}')
            np.save(OUT/f'{arm}-{split}.npy', score)
        del x
    (OUT/'fit.json').write_text(json.dumps(record, indent=2)+'\n')
    print(record, flush=True)


if __name__ == '__main__':
    main()
