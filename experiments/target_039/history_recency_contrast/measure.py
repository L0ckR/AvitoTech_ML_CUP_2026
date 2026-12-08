"""Within-user, chronology-supervised item preference transfer to random feeds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
from scipy.special import ndtri
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.retrieval.measure import (
    FIT_END, HISTORY, KEYS, R02, TRAIN, TUNE_END, VAL, fit_logit,
    item_vectors, load_scores, load_vectors, ordinal, padded, per_feed_ndcg, unit,
)

SHARDS = (2, 21, 79, 99, 118, 126, 188, 191, 194, 222, 256, 306, 455, 496, 509, 510)
SEED = 666
SOURCE_HOLD = 1789603200
CODE = 'history__event_type'
SID = ROOT / 'solution/sid-next-item-20261118/per_feed.parquet'
PROTOCOL = Path(__file__).with_name('protocol.json')
EPOCHS = 6
BATCH_SIZE = 256
WIDTH = 32


def context_mean(vectors, ids):
    keep = (ids > 0) & np.any(vectors != 0, axis=-1)
    for i in range(1, ids.shape[1]):
        keep[:, i] &= ~np.any(ids[:, :i] == ids[:, i, None], axis=1)
    return unit((vectors * keep[..., None]).sum(1)), keep.sum(1)


def raw_files(path):
    return sorted((path / 'impressions').glob('part-*.parquet'))


def compact_samples(path, excluded_users):
    files = [file for file in raw_files(path) if int(file.name.split('-')[1]) in SHARDS]
    if tuple(int(p.name.split('-')[1]) for p in files) != SHARDS:
        raise ValueError('Missing a pinned production shard')
    fields = ['feed_id', 'timestamp', 'user_id', 'user_embedding',
              *[pl.col(c).list.head(64) for c in (*HISTORY, CODE)]]
    samples = [pl.scan_parquet(file).select(fields)
               .filter((pl.col('user_id') > 0) & ~pl.col('user_id').is_in(excluded_users.implode()))
               .sort(pl.col('feed_id').hash(seed=SEED), 'feed_id').head(2048)
               for file in files]
    raw = (pl.concat(samples).sort('timestamp', 'feed_id')
           .unique('user_id', keep='first', maintain_order=True).collect())
    if raw['user_id'].n_unique() != len(raw) or raw['user_id'].min() <= 0:
        raise ValueError('Production users are not distinct and known')
    return raw, files


def source_pairs(raw, arrays):
    pieces = []
    old = slice(32, 64)
    center = slice(8, 32)
    for sample in raw.iter_slices(256):
        items, ix, cats, types = (padded(sample, key, 64) for key in (*HISTORY, CODE))
        user = unit(np.asarray(sample['user_embedding'].to_list(), dtype=np.float32))
        embeddings = item_vectors(ix, items, arrays)
        context, count = context_mean(embeddings[:, center], items[:, center])
        valid = (cats > 0) & (types > 0) & np.any(embeddings != 0, axis=-1)
        common = ((cats[:, :8, None] == cats[:, None, old]) &
                  (types[:, :8, None] == types[:, None, old]))
        # Exclude occurrences of the recency target in either input context or the opposite window.
        recent_seen = (items[:, :8, None] == items[:, None, 8:]).any(2)
        old_seen = (items[:, old, None] == items[:, None, :32]).any(2)
        allowed = (common & (valid[:, :8] & ~recent_seen)[:, :, None] &
                   (valid[:, old] & ~old_seen)[:, None, :] & (count >= 4)[:, None, None] &
                   np.any(user != 0, axis=1)[:, None, None])
        gaps = []
        for vector in (user, context):
            cosine = np.einsum('nhd,nd->nh', embeddings, vector)
            gaps.append(cosine[:, :8, None] - cosine[:, None, old])
        permitted = allowed & (np.abs(gaps[0]) <= .05) & (np.abs(gaps[1]) <= .05)
        distance = np.where(permitted, gaps[0] ** 2 + gaps[1] ** 2, np.inf).reshape(len(sample), -1)
        indices = distance.argmin(1)
        selected = np.flatnonzero(np.isfinite(distance.min(1)))
        recent = indices[selected] // 32
        earlier = indices[selected] % 32
        pieces.append((user[selected], context[selected], embeddings[selected, recent],
                       embeddings[selected, earlier + 32],
                       np.column_stack([gap[selected, recent, earlier] for gap in gaps]),
                       sample['timestamp'].to_numpy()[selected], sample['user_id'].to_numpy()[selected],
                       items[selected, recent], items[selected, earlier + 32]))
    return [np.concatenate(values, axis=0) for values in zip(*pieces, strict=True)]


class Recency(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(640, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, user, context, item):
        return self.network(torch.cat((item, user, context, item * user, item * context), -1) * 8).squeeze(-1)


def pair_correctness(value):
    return (value > 0) + .5 * (value == 0)


def source_comparisons(scores, uid):
    out = {}
    for control in ('shuffled', 'matched_cosines', 'user_cosine'):
        pair = paired_bootstrap(scores['real'] - scores[control], uid)
        out[f'real_vs_{control}'] = {
            'accuracy_delta': pair['delta_ndcg'], 'ci95': pair['ci95'],
            'samples': pair['samples'], 'pairs': pair['user_clusters'],
        }
    return out


def pretrain(examples, rows):
    user, context, recent, old, gaps, times, uid, recent_id, old_id = examples
    fit = np.flatnonzero(times < SOURCE_HOLD)
    held = np.flatnonzero(times >= SOURCE_HOLD)
    if len(fit) < 1000 or len(held) < 300 or np.intersect1d(uid[fit], uid[held]).size or np.any(recent_id == old_id):
        raise ValueError(f'Insufficient qualifying pairs or invalid splits: {len(fit)} fit, {len(held)} held')
    print(json.dumps({'source_rows': rows, 'source_fit': len(fit), 'source_held': len(held)}), flush=True)
    args = [torch.from_numpy(a) for a in (user, context, recent, old)]
    base = 4 * gaps.sum(1)
    base_tensor = torch.from_numpy(base)
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(fit) for _ in range(EPOCHS)]
    shuffled = torch.ones(len(user))
    shuffled[fit[rng.permutation(len(fit))[:len(fit) // 2]]] = -1
    only_cosine = base[held]
    source_scores = {'user_cosine': gaps[held, 0], 'context_cosine': gaps[held, 1], 'matched_cosines': only_cosine}
    models, budget = {}, {}
    for mode in ('real', 'shuffled'):
        torch.manual_seed(SEED)
        model = Recency()
        label = torch.ones(len(user)) if mode == 'real' else shuffled
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        losses = []
        for epoch in orders:
            for pos in range(0, len(epoch), BATCH_SIZE):
                take = epoch[pos:pos + BATCH_SIZE]
                u, c, a, b = [vector[take] for vector in args]
                margin = base_tensor[take] + model(u, c, a) - model(u, c, b)
                loss = F.softplus(-margin * label[take]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        models[mode] = model.eval()
        budget[mode] = {'parameters': sum(p.numel() for p in model.parameters()),
                        'actual_steps': len(losses), 'mean_loss': float(np.mean(losses))}
        with torch.inference_mode():
            u, c, a, b = [vector[held] for vector in args]
            residual = model(u, c, a).numpy() - model(u, c, b).numpy()
            source_scores[mode] = only_cosine + residual
            source_scores[f'{mode}_residual'] = residual
    fit_items = np.union1d(recent_id[fit], old_id[fit])
    unseen = ~np.isin(recent_id[held], fit_items) & ~np.isin(old_id[held], fit_items)
    correctness = {key: pair_correctness(values) for key, values in source_scores.items()}
    return models, {'sampled_users': rows, 'fit_pairs': len(fit), 'held_pairs': len(held),
                    'fit_ts': [int(times[fit].min()), int(times[fit].max())],
                    'held_ts': [int(times[held].min()), int(times[held].max())],
                    'same_item_across_source_dates': len(np.intersect1d(fit_items, np.r_[recent_id[held], old_id[held]])),
                    'pair_accuracy': {key: float(v.mean()) for key, v in correctness.items()},
                    'pair_comparisons': source_comparisons(correctness, uid[held]),
                    'unseen_item_robustness': {
                        'pairs': int(unseen.sum()),
                        'pair_accuracy': {key: float(v[unseen].mean()) for key, v in correctness.items()},
                    },
                    'held_max_abs_gaps': np.abs(gaps[held]).max(0).tolist(),
                    'held_mean_signed_gaps': gaps[held].mean(0).tolist(), 'trained_budget': budget}


@torch.inference_mode()
def randomized_features(raw, vectors, models):
    pieces = []
    for rows in raw.iter_slices(96):
        counts = rows['item_id'].list.len().to_numpy()
        user = unit(np.asarray(rows['user_embedding'].to_list(), dtype=np.float32))
        keys, ix = [padded(rows, f'context_{c}', 24) for c in ('id', 'ix')]
        histories = item_vectors(ix, keys, vectors)
        context, num_valid = context_mean(histories, keys)
        varied = rows.select('feed_id', 'item_id', 'item_id__embedding_idx', 'target').explode(
            'item_id', 'item_id__embedding_idx', 'target')
        y = item_vectors(varied['item_id__embedding_idx'].to_numpy(), varied['item_id'].to_numpy(), vectors)
        u, c = (np.repeat(v, counts, axis=0) for v in (user, context))
        use = np.repeat((num_valid >= 4) & np.any(user != 0, axis=1), counts) & np.any(y != 0, axis=1)
        predictions = {name: np.where(use, model(*(torch.from_numpy(x) for x in (u, c, y))).numpy(), 0)
                       for name, model in models.items()}
        features = {'user_cosine': np.einsum('nd,nd->n', y, u), 'context_cosine': np.einsum('nd,nd->n', y, c),
                    'supported': use, **predictions}
        pieces.append(varied.select(*KEYS, 'target').with_columns(*(pl.Series(k, v) for k, v in features.items())))
    return pl.concat(pieces).with_columns(pl.col(KEYS).cast(pl.Int64), pl.col('target').cast(pl.Int8)).sort(KEYS)


def arrays(rows, fit):
    f, i = [rows[k].to_numpy() for k in KEYS]
    fids, starts, counts = np.unique(f, return_index=True, return_counts=True)
    orig = load_scores(rows, fit)
    mean_rank = np.mean([ordinal(f, i, col) for col in orig.T], axis=0, dtype=np.float64)
    base_rank = ordinal(f, i, mean_rank)
    columns = [ndtri((mean_rank - .5) / np.repeat(counts, counts))]
    # Midrank keeps zero-coverage candidates tied in every feature arm.
    for name in ('user_cosine', 'context_cosine', 'real', 'shuffled'):
        values = rows[name].to_numpy()
        columns.append(np.concatenate([ndtri((rankdata(values[s:s+n]) - .5) / n) for s,n in zip(starts, counts)]))
    return np.column_stack(columns), fids, starts, counts, base_rank


def compare(raw, frame):
    meta = raw.select('feed_id', 'timestamp', 'user_id').with_columns(pl.col('feed_id').cast(pl.Int64)).sort('feed_id')
    t = meta['timestamp'].to_numpy()
    fit, held = meta.filter(t <= FIT_END), meta.filter(t > FIT_END)
    known_overlap = np.intersect1d(fit['user_id'], held['user_id'])
    fit_shared = fit['user_id'].is_in(pl.Series(known_overlap[known_overlap > 0]).implode()).to_numpy()
    fit_rows, val_rows = [frame.join(d.select('feed_id'), on='feed_id', how='semi').sort(KEYS) for d in (fit, held)]
    x, fids, starts, counts, _ = arrays(fit_rows, True)
    np.testing.assert_array_equal(fids, fit['feed_id'])
    keep = ~np.repeat(fit_shared, counts)
    fit_count = counts[~fit_shared]
    x = x[keep]
    fit_start = np.r_[0, fit_count.cumsum()[:-1]]
    y = fit_rows['target'].to_numpy()[keep].astype(np.float64)
    matrix, feed_ids, starts, counts, base = arrays(val_rows, False)
    f, i, target = (val_rows[k].to_numpy() for k in (*KEYS, 'target'))
    reference = pl.read_parquet(R02 / 'ensemble-validation.parquet').sort(KEYS)
    if not reference.select(*KEYS, 'target').equals(val_rows.select(*KEYS, 'target')) or len(reference) != 662210:
        raise ValueError('Official held candidate keys or labels differ')
    np.testing.assert_array_equal(base, reference['score'])
    np.testing.assert_array_equal(feed_ids, held['feed_id'])
    sid = pl.read_parquet(SID).join(held.select('feed_id'), on='feed_id', how='semi').sort('feed_id')
    np.testing.assert_array_equal(feed_ids, sid['feed_id'])
    r02 = per_feed_ndcg(f, target, base)[1]
    np.testing.assert_allclose(r02, sid['r02'], rtol=0, atol=1e-12)
    gate = (counts >= 51) & (counts <= 119)
    metrics = {'r02': r02, 'sid': np.where(gate, sid['deployment_behavioral'].to_numpy(), r02)}
    coefficients = {}
    for name, use in {'anchor': [0], 'cosine': [0, 1, 2], 'real': [0, 1, 2, 3], 'shuffled': [0, 1, 2, 4]}.items():
        weight = fit_logit(x[:, use], fit_start, fit_count, y)
        k = ordinal(f, i, matrix[:, use] @ weight)
        metrics[name] = per_feed_ndcg(f, target, k)[1]
        blend = per_feed_ndcg(f, target, ordinal(f, i, 3 * base + k))[1]
        metrics[f'{name}_retain_sid'] = np.where(gate, metrics['sid'], blend)
        coefficients[name] = weight.tolist()
    users = held['user_id'].to_numpy().astype(np.int64)
    users = np.where(users > 0, users, -1 - feed_ids)
    early = held['timestamp'].to_numpy() <= TUNE_END
    if (len(fit), int(early.sum()), int((~early).sum())) != (7543, 2069, 4811):
        raise ValueError('Official fit/held timing changed')
    pairs = [('real', 'shuffled'), ('real', 'cosine'), ('cosine', 'r02'), ('real', 'r02'),
             ('shuffled', 'r02'), ('real_retain_sid', 'shuffled_retain_sid'),
             ('real_retain_sid', 'cosine_retain_sid'), ('real_retain_sid', 'sid')]
    return {'excluded_shared_known_fit_feeds': int(fit_shared.sum()), 'fit_feeds': len(fit_count),
            'eval_candidates': len(val_rows), 'coefficients': coefficients,
            'splits': {name: {'feeds': int(split.sum()),
                             'supported_candidates': float(val_rows['supported'].to_numpy()[np.repeat(split, counts)].mean()),
                             'ndcg': {arm: float(v[split].mean()) for arm, v in metrics.items()},
                             'comparisons': {f'{a}_vs_{b}': paired_bootstrap((metrics[a] - metrics[b])[split], users[split])
                                             for a,b in pairs}}
                       for name, split in [('early', early), ('late', ~early)]}}


def run(output):
    protocol_bytes = PROTOCOL.read_bytes()
    json.loads(protocol_bytes)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    raw = pl.scan_parquet(raw_files(VAL)).select('feed_id', 'timestamp', 'user_id', 'user_embedding', 'item_id',
        'item_id__embedding_idx', 'target', pl.col(HISTORY[0]).list.slice(8, 24).alias('context_id'),
        pl.col(HISTORY[1]).list.slice(8, 24).alias('context_ix')).sort('feed_id').collect()
    excluded = raw.filter(pl.col('user_id') > 0)['user_id'].unique()
    p, source_files = compact_samples(TRAIN, excluded)
    print(json.dumps({'production_sampled_unique_users': len(p), 'randomized_excluded_known_users': len(excluded)}), flush=True)
    source = source_pairs(p, load_vectors(TRAIN))
    models, training = pretrain(source, len(p))
    print(json.dumps(training), flush=True)
    training['files'] = [path.name for path in source_files]
    ranks = randomized_features(raw, load_vectors(VAL), models)
    print(json.dumps({'randomized_candidates_encoded': len(ranks)}), flush=True)
    report = {
        'protocol_sha256': sha256(protocol_bytes).hexdigest(),
        'production': training,
        'randomized': compare(raw, ranks),
        'elapsed_seconds': time.monotonic() - start,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({wave: r['ndcg'] for wave,r in report['randomized']['splits'].items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
