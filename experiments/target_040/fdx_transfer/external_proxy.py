"""Fit one test-only imitation of the external ranks, then evaluate its fixed 20% rank vote on chronological val."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import lightgbm as lgb
from avito_ranker.metrics import ndcg_per_feed

from neural_prepare import write_json
from ..fdx_pilot import blend
from ..full_graph import pool
from ..swing.measure import offsets
from . import external_mix, release20 as rel, verify


PARAMS = dict(objective='regression', learning_rate=.08, num_leaves=31, min_data_in_leaf=200,
              max_bin=127, deterministic=True, force_col_wise=True, num_threads=3, seed=8345, verbosity=-1)
ROUNDS = 120


def features(split):
    table, row_feeds, keys = blend.load_split(blend.FLAT, split, rel.read_json(blend.ALIGNMENT)[split])
    frame = pl.DataFrame(keys, schema=verify.KEYS, orient='row')
    names = []
    for model in ('baseline', 'teacher', 'fdx'):
        values, _ = blend.load_scores(rel.CACHE / 'fdx-20pct', model, split, len(keys))
        frame = frame.with_columns(pl.Series(model, values))
        names.append(model)
    for model, checkpoint in [('graph', 'graph192-601/mean-544'), ('gru', 'gru128-1531/mean-512'),
                              ('light', 'light192-907/mean-512'), ('r02', 'graph-pool/r02')]:
        frame = pool.join_exact(frame, rel.CACHE / f'{checkpoint}-{split}.parquet', 'score', model)
        names.append(model)
    for name in ('f1', 'f2', 'f3', 'f4', 'f5', 'category_id'):
        values = np.load(blend.FLAT / split / f'cand_{name}.npy', allow_pickle=False)
        frame = frame.with_columns(pl.Series(name, values))
    for name in ('M', 'H'):
        frame = frame.with_columns(pl.Series(name, table[name].to_numpy()[row_feeds]))
    ranked = [*names, 'f1', 'f2', 'f3', 'f4', 'f5']
    frame = frame.with_columns([(pl.col(name).rank('average').over('feed_id') / pl.col('M'))
                                .cast(pl.Float32).alias(f'{name}_rank') for name in ranked])
    return frame, table, row_feeds


def midranks(frame, name):
    return frame.select(pl.col(name).rank('average').over('feed_id')).to_series().to_numpy()


def ordinal(frame, scores, secondary=None):
    feed, item = (frame[k].to_numpy() for k in verify.KEYS)
    starts, sizes = offsets(feed)
    order = np.lexsort((-item, scores, feed) if secondary is None else (-item, secondary, scores, feed))
    ranks = np.empty(len(feed), dtype=np.int32)
    ranks[order] = np.arange(len(feed)) - np.repeat(starts, sizes) + 1
    return ranks


def fidelity(panel):
    frame = panel.sort(verify.KEYS)
    starts, sizes = offsets(frame['feed_id'].to_numpy())
    groups = SimpleNamespace(starts=starts, sizes=sizes, maximum=np.repeat(sizes, sizes))
    arrays = [(midranks(frame, k), ordinal(frame, frame[k].to_numpy())) for k in ('external', 'proxy')]
    return external_mix.compare(groups, *arrays)


def chronological(predictions, meta):
    path, recipe, signature = rel.temporal(rel.CACHE / 'fdx-20pct', rel.CACHE / 'fdx-transfer-20pct')
    tree = verify.prediction_columns(path, ['score']).rename({'score': 'tree'}).sort(verify.KEYS)
    frame = tree.join(predictions, on=verify.KEYS, how='left', validate='1:1', maintain_order='left')
    tree_mid, proxy_mid = (midranks(frame, name) for name in ('tree', 'proxy'))
    vote = 4*(2*tree_mid).astype('i8') + (2*proxy_mid).astype('i8')
    proposed = ordinal(frame, vote, tree['tree'].to_numpy())
    frame = frame.with_columns(pl.Series('mixed', proposed.astype('f4')))
    scope, panels = verify.roster(frame, verify.RAW)
    if scope != 'held':
        raise ValueError('Expected validation predictions for exactly the chronological held feeds')
    scorer, scorer_sha = verify.validation.organizer_scorer(verify.OFFICIAL_ZIP)
    waves = {}
    for wave, panel in panels.items():
        panel = panel.sort(verify.KEYS)
        starts, sizes = offsets(panel['feed_id'].to_numpy())
        users = panel[starts].select('feed_id').join(meta.select('feed_id', 'user_id'), on='feed_id',
                                                      how='left', validate='1:1', maintain_order='left')
        vals, feed = {}, {}
        for k in ('tree', 'mixed', 'proxy'):
            vals[k] = scorer(panel.select('feed_id', 'target', pl.col(k).alias('score')))['ndcg']
            feed[k] = ndcg_per_feed(panel[k].to_numpy(), panel['target'].to_numpy(), starts, sizes)
            np.testing.assert_allclose(vals[k], feed[k].mean(), atol=1e-10, rtol=0)
        np.testing.assert_allclose(vals['tree'], verify.report_wave(recipe, wave)['ndcg']['fdx_logits'], atol=1e-10, rtol=0)
        paired = blend.pair(feed['mixed'], feed['tree'], users['user_id'].to_numpy(), users['feed_id'].to_numpy())
        waves[wave] = dict(feeds=len(users), ndcg=vals, mixed_minus_tree=paired)
    return dict(waves=waves, temporal_tree_receipt_sha256=signature, organizer_scorer_sha256=scorer_sha)


def run(out):
    parents = rel.read_json(out / 'comparison.json')['parents']
    frame, tbl, ids = features('test')
    names = [name for name in frame.columns if name not in verify.KEYS]
    target_frame = frame.select(verify.KEYS)
    for name in ('E155', 'E125b'):
        info = parents[name]
        target_frame = pool.join_exact(target_frame, rel.checked(Path(info['file']), info['sha256']), 'score', name)
    targets = ((midranks(target_frame, 'E155') + midranks(target_frame, 'E125b')) /
               (2*frame['M'].to_numpy())).astype('f4')
    buyers = tbl['user_id'].to_numpy()
    groups = np.where(buyers > 0, buyers, -1 - tbl['feed_id'].to_numpy().astype('i8'))
    unique = np.unique(groups)
    chosen = np.random.default_rng(8345).permutation(unique)[:int(.6*len(unique))]
    val_meta = pl.read_parquet(blend.FLAT / 'val/feeds.parquet', columns=['user_id'])
    known_val = val_meta.filter(pl.col('user_id') > 0)['user_id'].unique().to_numpy()
    train = np.isin(groups, chosen) & ~np.isin(buyers, known_val)
    hold = ~np.isin(groups, chosen)
    if np.intersect1d(groups[train], groups[hold]).size or np.intersect1d(buyers[train], known_val).size:
        raise ValueError('Buyer overlap in external rank imitation')
    fit, test = train[ids], hold[ids]
    x = frame.select(pl.col(names).cast(pl.Float32)).to_numpy()
    w = 1. / frame['M'].to_numpy()[fit]
    train_data = lgb.Dataset(x[fit], label=targets[fit], weight=w/w.mean(), feature_name=names)
    model = lgb.train(PARAMS, train_data, num_boost_round=ROUNDS)
    panel = frame.select(verify.KEYS).filter(pl.Series(test)).with_columns(
        pl.Series('external', targets[test]), pl.Series('proxy', model.predict(x[test], num_threads=3)))
    measured = fidelity(panel)
    counts = dict(fit_feeds=int(train.sum()), fit_rows=int(fit.sum()), hold_feeds=int(hold.sum()),
                  hold_rows=int(test.sum()), removed_chosen_feeds_with_val_buyers=int((~(train | hold)).sum()),
                  fit_test_group_overlap=0, fit_known_val_buyer_overlap=0)
    del x, frame, target_frame, panel, train_data
    frame, meta, _ = features('val')
    val = frame.select(verify.KEYS).with_columns(pl.Series('proxy', model.predict(
        frame.select(pl.col(names).cast(pl.Float32)).to_numpy(), num_threads=3).astype('f4')))
    if not val['proxy'].is_finite().all():
        raise ValueError('Nonfinite validation predictions')
    waves = chronological(val, meta)
    report = dict(interpretation='Diagnostic of a test-trained imitation. External validation forecasts are unavailable.',
                  target='Equal mean of E155 and E125b within-feed percentile ranks. Equal weight per training feed.',
                  fixed_validation_vote={'tree_percent': 80, 'imitation_percent': 20},
                  source_sha256={k:parents[k]['sha256'] for k in ('E155','E125b')}, features=names, split=counts,
                  split_seed=8345, lgb_version=lgb.__version__, parameters=PARAMS, iterations=ROUNDS,
                  test_holdout_imitation_fidelity=measured, validation=waves)
    write_json(out / 'proxy.json', report)
    print('Imitation fidelity', measured, 'chronological deltas',
          {k: v['mixed_minus_tree']['delta_ndcg'] for k,v in waves['waves'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=rel.HERE / 'external-20pct')
    run(parser.parse_args().output)
