"""Production user-audience × item-prototype interaction above the exposure policy."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.conditional_item_utility.measure import NUM_CELLS, normalize_by_feed, starts
from experiments.target_039.retrieval.measure import TRAIN, VAL, load_vectors

SEED = 613041
USERS, ITEMS, CATEGORIES = 24, 32, 64
DIM = 128
SHRINK = 8.0
LENGTH_BOUNDS = [25, 50, 120, 250]
INVENTORY = Path('/tmp/avito-hindsight-expanded-039/inventory.json')
OUT = Path('/tmp/avito-audience-response-039')
INDEX = 'item_id__embedding_idx'
IMPRESSION = ['item_id', INDEX, 'category_id', 'target', 'pos', 'f1', 'f4', 'f5']
COLUMNS = ['feed_id', 'timestamp', 'user_id', 'user_embedding', *IMPRESSION]


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)


def spherical(values, count, rng):
    values = unit(values)
    values = values[values.any(axis=1)]
    count = min(count, len(values) // 8)
    if count < 2:
        return np.empty((0, DIM), np.float32)
    centers = values[rng.choice(len(values), count, replace=False)].copy()
    for _ in range(15):
        index = (values @ centers.T).argmax(axis=1)
        sums = np.empty_like(centers)
        for k in range(count):
            sums[k] = values[index == k].sum(axis=0)
        present = sums.any(axis=1)
        centers[present] = unit(sums[present])
    return centers


def nearest(values, centers):
    """Two closest spherical centers. The soft weights also apply when fitting the bank."""
    cosine = unit(values) @ centers.T
    codes = np.argpartition(cosine, -2, axis=1)[:, -2:]
    logits = np.take_along_axis(cosine, codes, axis=1) * 16
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return codes, weights / weights.sum(axis=1, keepdims=True)


class Bank:
    def __init__(self, user_centers, item_centers, num_centers, signal, placebo):
        self.user_centers = user_centers
        self.item_centers = item_centers
        self.num_centers = num_centers
        self.signal = signal
        self.placebo = placebo

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as bundle:
            return cls(**{name: bundle[name] for name in ('user_centers', 'item_centers', 'num_centers', 'signal', 'placebo')})

    def encode_items(self, item_vectors, categories):
        codes = np.zeros((len(categories), 2), np.int32)
        weights = np.zeros((len(categories), 2), np.float32)
        valid = np.any(item_vectors != 0, axis=1)
        for category in np.unique(categories[valid]):
            if not 0 <= category < CATEGORIES or self.num_centers[category] < 2:
                valid[categories == category] = False
                continue
            rows = np.flatnonzero(valid & (categories == category))
            support = self.item_centers[category, :self.num_centers[category]]
            ix, w = nearest(item_vectors[rows], support)
            codes[rows] = int(category) * ITEMS + ix
            weights[rows] = w
        return codes, weights, valid

    def score(self, user_vectors, item_vectors, categories, feed_index):
        categories = np.asarray(categories)
        feed_index = np.asarray(feed_index, dtype=np.int64)
        users, uw = nearest(user_vectors, self.user_centers)
        items, iw, valid = self.encode_items(np.asarray(item_vectors), categories)
        valid &= np.asarray(user_vectors).any(axis=1)[feed_index]
        scores = {}
        for key, table in (('signal', self.signal), ('placebo', self.placebo)):
            score = np.zeros(len(items), np.float32)
            for i in range(2):
                for j in range(2):
                    score += uw[feed_index, i] * iw[:, j] * table[users[feed_index, i], items[:, j]]
            score[~valid] = 0
            scores[key] = score
        return {**scores, 'valid': valid}


def read_eligible(path, cutoff, banned):
    frame = pl.read_parquet(path, columns=COLUMNS)
    prior = frame.filter(pl.col('timestamp') < cutoff)
    frame = prior.filter(~pl.col('user_id').is_in(banned.implode()))
    return frame, len(prior) - len(frame)


def arrays(frame):
    sizes = frame['item_id'].list.len().to_numpy().astype(np.int32)
    feed = np.repeat(np.arange(len(frame), dtype=np.int32), sizes)
    user = frame['user_embedding'].explode().to_numpy().reshape(-1, DIM)
    ix, cat, target, pos, f1, f4, f5 = (frame[key].explode().to_numpy() for key in [INDEX, 'category_id', 'target', 'pos', 'f1', 'f4', 'f5'])
    ix = np.where(frame['item_id'].explode().to_numpy() > 0, ix, -1)
    maxpos = np.repeat(frame['pos'].list.max().to_numpy(), sizes)
    position = np.digitize(pos, [1, 5, 15, 30, 80, 150])
    terminal = np.where(maxpos < 30, maxpos - 2, maxpos) == pos
    a, b, c = (np.digitize(np.nan_to_num(x, nan=.5), [.33, .66]) for x in [f1, f4, f5])
    if cat.min() < 0 or cat.max() >= CATEGORIES:
        raise ValueError('Unexpected released category')
    cell = ((cat.astype(np.int32) * 7 + position) * 2 + terminal) * 27 + a * 9 + b * 3 + c
    size_group = np.digitize(sizes, LENGTH_BOUNDS)
    full_cell = size_group[feed] * NUM_CELLS + cell
    if np.any(np.add.reduceat(target.astype(np.float32), starts(sizes)) <= 0):
        raise ValueError('Feed lacks a positive')
    mass = normalize_by_feed(target.astype(np.float32), sizes)
    return user, sizes, feed, ix, cat, mass, full_cell, size_group


def propensity_rates(count, positive):
    length_groups = len(LENGTH_BOUNDS) + 1
    pooled = (positive.reshape(-1, NUM_CELLS).sum(axis=0) + .2) / (count.reshape(-1, NUM_CELLS).sum(axis=0) + 20)
    return (positive + 40 * np.tile(pooled, length_groups)) / (count + 40)


def policy_and_centers(paths, cutoff, banned, vectors, rng):
    count = np.zeros(NUM_CELLS * (len(LENGTH_BOUNDS) + 1))
    positive = np.zeros_like(count)
    user_sample, item_sample = [], [[] for _ in range(CATEGORIES)]
    nfeeds = skipped = 0
    for path in paths:
        frame, excluded = read_eligible(path, cutoff, banned)
        user, sizes, _, ix, cat, mass, cell, _ = arrays(frame)
        count += np.bincount(cell, minlength=len(count))
        positive += np.bincount(cell, weights=mass, minlength=len(count))
        user_sample.append(user[rng.choice(len(user), min(3072, len(user)), replace=False)])
        for category in np.unique(cat):
            ids = np.unique(ix[(cat == category) & (ix >= 0)])
            item_sample[category].append(rng.choice(ids, min(768, len(ids)), replace=False))
        skipped += excluded
        nfeeds += len(sizes)
    rates = propensity_rates(count, positive)
    users = spherical(np.concatenate(user_sample), USERS, rng)
    if len(users) != USERS:
        raise ValueError('Insufficient production user-vector coverage')
    item_centers = np.zeros((CATEGORIES, ITEMS, DIM), np.float32)
    num_centers = np.zeros(CATEGORIES, np.int32)
    for category, samples in enumerate(item_sample):
        if samples:
            ids = np.unique(np.concatenate(samples))
            centers = spherical(vectors[ids], ITEMS, rng)
            item_centers[category, :len(centers)] = centers
            num_centers[category] = len(centers)
    empty = np.zeros((USERS, CATEGORIES * ITEMS), np.float64)
    bank = Bank(users, item_centers, num_centers, empty, empty.copy())
    return rates.astype(np.float32), bank, {'feeds': nfeeds, 'candidates': int(count.sum()), 'excluded_feeds_known_val_users': skipped}


def matched_shuffle(day, length, valid, rng):
    strata = (day.astype(np.int64) * (len(LENGTH_BOUNDS) + 1) + length) * 2 + valid
    order = np.lexsort((rng.random(len(day)), strata))
    begin = np.r_[0, 1 + np.flatnonzero(np.diff(strata[order]))]
    end = np.r_[begin[1:] - 1, len(day) - 1]
    donor = np.empty(len(day), dtype=np.int32)
    donor[order] = np.roll(order, -1)
    donor[order[end]] = order[begin]
    return donor


def interaction(observed, expected):
    # Independence against the nonuniform policy exposure using multiplicative row and column effects.
    # A tiny positive anchor keeps empty margins well defined. Its total mass is <0.05 feed.
    target = observed + 1e-6
    fitted = expected + 1e-6
    for _ in range(100):
        fitted *= target.sum(axis=1, keepdims=True) / fitted.sum(axis=1, keepdims=True)
        fitted *= target.sum(axis=0, keepdims=True) / fitted.sum(axis=0, keepdims=True)
    discrepancy = np.max(np.abs(target.sum(axis=1) - fitted.sum(axis=1)))
    return np.log((observed + SHRINK) / (fitted + SHRINK)).astype(np.float32), float(discrepancy)


def accumulate(bucket, bank, vectors, user, feed, ix, cat, actual, expected, donor):
    user_code, user_weight = nearest(user, bank.user_centers)
    valid_user = user.any(axis=1)
    candidate_support = 0
    positive_support = 0.0
    for start in range(0, len(feed), 32768):
        sl = slice(start, start + 32768)
        current_ix = ix[sl]
        raw = vectors[np.maximum(current_ix, 0)]
        raw[current_ix < 0] = 0
        code, weight, valid = bank.encode_items(raw, cat[sl])
        original_feed = feed[sl]
        valid &= valid_user[original_feed]
        candidate_support += int(valid.sum())
        positive_support += float(actual[sl][valid].sum())
        weight[~valid] = 0
        for h, group in enumerate((original_feed, donor[original_feed])):
            for i in range(2):
                for j in range(2):
                    key = user_code[group, i] * (CATEGORIES * ITEMS) + code[:, j]
                    soft = user_weight[group, i] * weight[:, j]
                    for k, value in enumerate((actual, expected)):
                        hist = np.bincount(key, weights=soft * value[sl], minlength=USERS * CATEGORIES * ITEMS)
                        bucket[h, k] += hist.reshape(USERS, -1)
    return candidate_support, positive_support


def run(out, inventory):
    paths = []
    entries = json.loads(inventory.read_text())
    for name, item in sorted(entries.items()):
        path = Path(item['path'])
        if zlib.crc32(path.read_bytes()) != item['crc32']:
            raise ValueError(f'Production CRC mismatch for {name}')
        paths.append(path)
    val_paths = sorted((VAL / 'impressions').glob('*.parquet'))
    val_metadata = pl.read_parquet(val_paths, columns=['timestamp', 'user_id'])
    cutoff = int(val_metadata['timestamp'].min())
    banned = val_metadata.filter(pl.col('user_id') > 0)['user_id'].unique()
    rng = np.random.default_rng(SEED)
    calib = set(rng.permutation(len(paths))[:8].tolist())
    calibration = [path for i, path in enumerate(paths) if i in calib]
    production = [path for i, path in enumerate(paths) if i not in calib]
    vectors = load_vectors(TRAIN)
    rates, bank, calib_diag = policy_and_centers(calibration, cutoff, banned, vectors, rng)
    print('Propensity and codebooks ready', flush=True)
    bucket = np.zeros((2, 2, USERS, CATEGORIES * ITEMS), np.float64)
    stats = dict(feeds=0, candidates=0, usable_candidates=0, usable_positive_mass=0., excluded_feeds_known_val_users=0, donor_changed=0, donor_segment_changed=0, min_timestamp=2**31, max_timestamp=0)
    for n, path in enumerate(production, 1):
        frame, skipped = read_eligible(path, cutoff, banned)
        user, sizes, feed, ix, cat, actual, cell, length = arrays(frame)
        time = frame['timestamp'].to_numpy()
        donor = matched_shuffle(time // 86400, length, user.any(axis=1), rng)
        probability = normalize_by_feed(rates[cell], sizes)
        usable, usable_mass = accumulate(bucket, bank, vectors, user, feed, ix, cat, actual, probability, donor)
        closest = (unit(user) @ bank.user_centers.T).argmax(axis=1)
        stats['donor_segment_changed'] += int((closest != closest[donor]).sum())
        stats['feeds'] += len(frame)
        stats['candidates'] += len(ix)
        stats['usable_candidates'] += usable
        stats['usable_positive_mass'] += usable_mass
        stats['min_timestamp'] = min(stats['min_timestamp'], int(time.min()))
        stats['max_timestamp'] = max(stats['max_timestamp'], int(time.max()))
        stats['excluded_feeds_known_val_users'] += skipped
        stats['donor_changed'] += int((donor != np.arange(len(donor))).sum())
        if n % 8 == 0 or n == len(production):
            print(f'{n}/{len(production)} shards; {stats["candidates"]:,} candidates', flush=True)
    signal, error = interaction(*bucket[0])
    placebo, placebo_error = interaction(*bucket[1])
    out.mkdir(parents=True, exist_ok=True)
    bundle_path = out / 'bank.npz'
    np.savez_compressed(bundle_path, user_centers=bank.user_centers, item_centers=bank.item_centers,
                        num_centers=bank.num_centers, signal=signal, placebo=placebo)
    info = {'seed': SEED, 'known_randomized_users_excluded': len(banned), 'earliest_randomized_timestamp_exclusive': cutoff,
            'inputs_crc32': {k: v['crc32'] for k, v in sorted(entries.items())},
            'calibration_files': [p.name for p in calibration], 'production_files': [p.name for p in production],
            'registry': str(TRAIN / 'item_embeddings'), 'registry_shape': vectors.shape,
            'calibration': calib_diag, 'bank': stats, 'max_row_margin_error': [error, placebo_error],
            'user_centers': USERS, 'item_centers_by_category': bank.num_centers.tolist(),
            'joint_cells_with_expected_mass_ge_8': [int((b[1] >= SHRINK).sum()) for b in bucket],
            'total_mass_by_arm_obs_exp': bucket.sum(axis=(2, 3)).tolist(),
            'signal_placebo_rms': [float(np.sqrt(np.average(t * t, weights=b[1]))) for t, b in zip([signal, placebo], bucket)],
            'bank_sha256': hashlib.sha256(bundle_path.read_bytes()).hexdigest()}
    (out / 'bank-diagnostics.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--inventory', type=Path, default=INVENTORY)
    args = parser.parse_args()
    run(args.out, args.inventory)
