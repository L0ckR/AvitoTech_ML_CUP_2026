"""Check whether interaction tables learned on 54 shards predict responses in the other eight."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from .bank import (
    Bank, INVENTORY, LENGTH_BOUNDS, NUM_CELLS, OUT, TRAIN, VAL,
    arrays, load_vectors, normalize_by_feed, propensity_rates, read_eligible, starts,
)


def loss(signal, probability, mass, sizes):
    # The maximum absolute correction is small; float64 keeps both terms well resolved.
    s = signal.astype(np.float64)
    offset = starts(sizes)
    norm = np.add.reduceat(probability.astype(np.float64) * np.exp(s), offset)
    return -np.add.reduceat(mass * (np.log(probability) + s), offset) + np.log(norm)


def user_interval(difference, users):
    _, group = np.unique(users, return_inverse=True)
    n = np.bincount(group)
    value = np.bincount(group, weights=difference)
    rng = np.random.default_rng(613042)
    draws = []
    for _ in range(2000):
        sample = rng.integers(len(n), size=len(n))
        draws.append(value[sample].sum() / n[sample].sum())
    return {'loss_reduction': float(difference.mean()),
            'ci95_user_bootstrap': np.quantile(draws, [.025, .975]).tolist(), 'user_clusters': len(n)}


def main(out, inventory):
    diag = json.loads((out / 'bank-diagnostics.json').read_text())
    bank = Bank.load(out / 'bank.npz')
    lookup = json.loads(inventory.read_text())
    paths = [Path(lookup[name]['path']) for name in diag['calibration_files']]
    meta = pl.read_parquet(sorted((VAL / 'impressions').glob('*.parquet')), columns=['timestamp', 'user_id'])
    cutoff = int(meta['timestamp'].min())
    banned = meta.filter(pl.col('user_id') > 0)['user_id'].unique()
    # Read only compact columns for the source count; this avoids a second pass through vectors.
    sources = [Path(lookup[name]['path']) for name in diag['production_files']]
    labels = (pl.scan_parquet(sources).filter((pl.col('timestamp') < cutoff) & ~pl.col('user_id').is_in(banned.implode()))
              .select(pl.col('target').list.sum().sum()).collect().item())
    counters = np.zeros((2, 2, NUM_CELLS * (len(LENGTH_BOUNDS) + 1)), dtype=np.float64)
    pieces = []
    vectors = load_vectors(TRAIN)
    for n, path in enumerate(paths):
        frame, _ = read_eligible(path, cutoff, banned)
        user, sizes, feed, ix, cat, mass, cell, _ = arrays(frame)
        fold = n % 2
        counters[fold, 0] += np.bincount(cell, minlength=counters.shape[-1])
        counters[fold, 1] += np.bincount(cell, weights=mass, minlength=counters.shape[-1])
        true = np.zeros(len(feed), np.float32)
        placebo = np.zeros_like(true)
        for start in range(0, len(feed), 32768):
            part = slice(start, start + 32768)
            vec = vectors[ix[part].clip(0)]
            vec[ix[part] < 0] = 0
            score = bank.score(user, vec, cat[part], feed[part])
            true[part], placebo[part] = score['signal'], score['placebo']
        uid, fid = (frame[key].to_numpy() for key in ['user_id', 'feed_id'])
        users = np.where(uid > 0, uid.astype(np.int64), -fid.astype(np.int64) - 1)
        pieces.append((path.name, fold, sizes, cell, mass, true, placebo, users))
    all_losses, users, shards = [], [], []
    for name, fold, sizes, cell, mass, true, placebo, group in pieces:
        count, positive = counters[1-fold]
        rates = propensity_rates(count, positive)
        probability = normalize_by_feed(rates[cell], sizes)
        losses = np.stack([loss(x, probability, mass, sizes) for x in (np.zeros_like(true), true, placebo)], axis=1)
        all_losses.append(losses)
        users.append(group)
        shards.append({'name': name, 'fold': fold, 'feeds': len(sizes), 'candidates': len(cell),
                       'positive_rows': int((mass > 0).sum()), 'means': losses.mean(axis=0).tolist(),
                       'true_gain_over_placebo': float(np.mean(losses[:, 2] - losses[:, 1]))})
    losses = np.concatenate(all_losses)
    base, signal, placebo = losses.T
    users = np.concatenate(users)
    report = {'metric': 'Mean per-feed ListNet cross-entropy, lower is better. All candidates and fixed unit log-interaction coefficient.',
              'note': 'Held shards for audience response totals. Their covariates learned the prototype dictionaries. Their labels entered the pooled nuisance policy used by the donor bank. The evaluation baseline itself is cross-fitted across disjoint four-shard folds.',
              'known_randomized_users_excluded': len(banned), 'donor_positive_rows': int(labels),
              'feeds': len(users), 'candidates': sum(s['candidates'] for s in shards), 'positive_rows': sum(s['positive_rows'] for s in shards),
              'means': {'policy': float(base.mean()), 'true': float(signal.mean()), 'placebo': float(placebo.mean())},
              'true_over_policy': user_interval(base - signal, users), 'true_over_placebo': user_interval(placebo - signal, users),
              'placebo_over_policy': user_interval(base - placebo, users), 'shards': shards}
    (out / 'production-check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'shards'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--inventory', type=Path, default=INVENTORY)
    args = parser.parse_args()
    main(args.out, args.inventory)
