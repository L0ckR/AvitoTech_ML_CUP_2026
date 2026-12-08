"""Measure repeated semantic interests in the user's older ordered events."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.learner.context import normalize, vectors
from experiments.target_039.learner.fit import FIT_END, KEYS, TUNE_END
from experiments.target_039.new_signal.positive_regimes import CONTEXT

VAL = Path('/tmp/avito-model-plan/real_val')
WORK = Path('/tmp/avito-error-led-recurrence')
SEED = 763981
RECENT = 32
BASE_FEATURES = ('raw_old_only', 'recent_max', 'old_max', 'recent_n85', 'old_n85', 'old_n80',
                 'history_length', 'old_valid')
CHRON_FEATURES = ('episodes85', 'episodes80', 'span85', 'last85', 'gap85', 'latest_bout85')


def gather(book, indices):
    indices = np.asarray(indices, np.int64)
    if ((indices < -1) | (indices >= len(book))).any():
        raise ValueError('Invalid split-local vector index')
    out = np.zeros((len(indices), book.shape[1]), np.float32)
    good = indices >= 0
    out[good] = book[indices[good]]
    return out


def chronology(similar):
    n = len(similar)
    out = np.zeros((n, len(CHRON_FEATURES)), np.float32)
    for k, threshold in enumerate((.85, .80)):
        rows, pos = np.nonzero(similar >= threshold)
        if not len(rows):
            continue
        new = np.r_[True, rows[1:] != rows[:-1]]
        # At least eight other events must separate the previous and next matching listing.
        separated = np.r_[False, (~new[1:]) & (np.diff(pos) >= 9)]
        episodes = new | separated
        out[:, k] = np.minimum(3, np.bincount(rows[episodes], minlength=n))
        if k == 1:
            continue
        last = np.r_[new[1:], True]
        index = np.flatnonzero(new)
        seen = rows[index]
        out[seen, 2] = pos[last] - pos[new]
        out[seen, 3] = RECENT + pos[new] + 1
        out[seen, 5] = np.diff(np.r_[index, len(rows)])
        split = np.flatnonzero(separated)
        if len(split):
            first = split[np.r_[True, np.diff(rows[split]) != 0]]
            split_rows = rows[first]
            out[split_rows, 4] = pos[first] - pos[first - 1] - 1
            out[split_rows, 5] = first - index[np.searchsorted(seen, split_rows)]
    return out


def features(candidate_ids, candidate_vectors, history_ids, history_vectors, feed_id):
    """Newest-first, fixed event slots. The two arms differ only in order after event 32."""
    ci = np.asarray(candidate_ids, np.int64)
    hi = np.asarray(history_ids, np.int64)[:256]
    c, cn = normalize(np.asarray(candidate_vectors, np.float32))
    h, hn = normalize(np.asarray(history_vectors, np.float32)[:256])
    if c.shape[0] != len(ci) or h.shape[0] != len(hi):
        raise ValueError('Item IDs and vector arrays are not aligned')
    sim = c @ h.T
    valid = (cn[:, None] > 0) & (hn[None, :] > 0)
    raw = np.where(valid, sim, -1.)
    raw_recent = raw[:, :RECENT].max(axis=1, initial=-1.)
    raw_old = raw[:, RECENT:].max(axis=1, initial=-1.)
    # Deduplicate before permuting. Unmapped or duplicate event slots remain in place.
    usable = np.flatnonzero((hi > 0) & (hn > 0))
    keep = np.zeros(len(hi), bool)
    first = np.unique(hi[usable], return_index=True)[1]
    keep[usable[first]] = True
    match = (ci[:, None] != hi[None, :]) & keep & (ci[:, None] > 0) & (cn[:, None] > 0)
    sim = np.where(match, sim, -1.)
    recent, old = sim[:, :RECENT], sim[:, RECENT:]
    base = ( ((raw_recent < .85) & (raw_old >= .85)).astype(np.int8),
             recent.max(axis=1, initial=-1.), old.max(axis=1, initial=-1.),
             (recent >= .85).sum(axis=1), (old >= .85).sum(axis=1), (old >= .80).sum(axis=1),
             np.full(len(ci), len(hi), dtype=np.int16), match[:, RECENT:].sum(axis=1))
    output = {k: (v.astype(np.float32) if k in ('recent_max', 'old_max') else v.astype(np.int16))
              for k, v in zip(BASE_FEATURES, base, strict=True)}
    true = chronology(old)
    shuffled = old.copy()
    old_slots = np.flatnonzero(keep[RECENT:])
    if len(old_slots) > 1:
        code = int(feed_id) % (1 << 64)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, code & 0xffffffff, code >> 32]))
        donors = rng.permutation(old_slots)
        shuffled[:, old_slots] = old[:, donors]
        # For a candidate that occurs in the suffix, its own event remains excluded in its original slot.
        if np.intersect1d(ci, hi[RECENT:][old_slots]).size:
            for row in np.flatnonzero(np.isin(ci, hi[RECENT:][old_slots])):
                original = old_slots[hi[RECENT:][old_slots] != ci[row]]
                assigned = donors[hi[RECENT:][donors] != ci[row]]
                shuffled[row] = old[row]
                shuffled[row, original] = old[row, assigned]
    control = chronology(shuffled)
    for arm, values in (('true', true), ('control', control)):
        for name, value in zip(CHRON_FEATURES, values.T, strict=True):
            output[f'{arm}_{name}'] = value.astype(np.int16)
    return output


def materialize(out):
    book = vectors(VAL)
    frames = []
    columns = ['feed_id', 'timestamp', 'item_id', 'item_id__embedding_idx', 'history__item_id',
               'history__item_id__embedding_idx']
    paths = sorted((VAL / 'impressions').glob('*.parquet'))
    for i, path in enumerate(paths):
        frame = pl.read_parquet(path, columns=columns)
        groups = []
        for feed, time, ids, ix, hi, hx in frame.iter_rows():
            row = features(ids, gather(book, ix), hi, gather(book, hx), feed)
            groups.append(pl.DataFrame(dict(feed_id=np.full(len(ids), feed, np.int32),
                                            item_id=np.asarray(ids, np.int32),
                                            timestamp=np.full(len(ids), time, np.int32), **row)))
        frames.append(pl.concat(groups))
        if i % 16 == 15:
            print('randomized feature shards', i + 1, '/', len(paths), flush=True)
    result = pl.concat(frames).sort(KEYS)
    benchmark = (pl.scan_parquet(CONTEXT / '*.parquet')
                 .select(*KEYS, ((pl.col('history_32_max') < .85) & (pl.col('history_256_max') >= .85)).alias('mask'))
                 .sort(KEYS).collect())
    if result.height != 1_389_971 or result.select(KEYS).n_unique() != result.height or not result.select(KEYS).equals(benchmark.select(KEYS)):
        raise ValueError('Incorrect candidate key universe')
    flips = int((result['raw_old_only'].cast(pl.Boolean) != benchmark['mask']).sum())
    if flips:
        raise ValueError(f'{flips} old-only masks differ from original audit')
    split = pl.when(pl.col('timestamp') <= FIT_END).then(pl.lit('fit')).when(pl.col('timestamp') <= TUNE_END).then(pl.lit('early')).otherwise(pl.lit('late'))
    order_changed = pl.any_horizontal([pl.col(f'true_{name}') != pl.col(f'control_{name}')
                                       for name in CHRON_FEATURES])
    coverage = result.with_columns(split.alias('wave')).group_by('wave').agg(
        pl.len().alias('candidates'), pl.col('feed_id').n_unique().alias('feeds'),
        pl.col('raw_old_only').sum().alias('raw_old_only_candidates'),
        (pl.col('old_n85') > 0).sum().alias('candidates_old_unique_neighbor'),
        (pl.col('true_episodes85') >= 2).sum().alias('candidates_multiple_bouts'),
        ((pl.col('true_episodes85') >= 2) & (pl.col('raw_old_only') > 0)).sum().alias('old_only_with_multiple_bouts'),
        ((pl.col('control_episodes85') >= 2) & (pl.col('raw_old_only') > 0)).sum().alias('old_only_shuffled_multiple_bouts'),
        ((pl.col('raw_old_only') > 0) & order_changed).sum().alias('old_only_chronology_differs_from_placebo'),
        ((pl.col('raw_old_only') > 0) & (pl.col('old_n85') == 0)).sum().alias('old_only_without_distinct_neighbor'),
    ).sort('wave').to_dicts()
    out.mkdir(parents=True, exist_ok=True)
    partial = out / 'rows.partial'
    result.drop('timestamp').write_parquet(partial, compression='zstd')
    partial.replace(out / 'rows.parquet')
    report = {'coverage': coverage, 'original_audit_mask_mismatches': flips, 'shuffle_seed': SEED}
    (out / 'recurrence-coverage.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WORK)
    args = parser.parse_args()
    materialize(args.output)
