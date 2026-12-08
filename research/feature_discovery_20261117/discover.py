"""Past-only feature screening with score-matched contrasts; no model fitting."""

import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BASE = Path('/tmp/avito-ml-cup-2026')
RAW_VAL = Path('/tmp/avito-model-plan/real_val')
RAW_TRAIN = BASE / 'neural-raw/train'
RAW_TEST = BASE / 'neural-raw/test'
PREDICTIONS = BASE / 'history-neural-production-r01/validation_predictions.parquet'
TREE = BASE / 'tie-audit/validation_tertiary.parquet'
PROTOCOL = json.loads((HERE / 'protocol_exploratory_v2.json').read_text())
NAMES = PROTOCOL['feature_names']
SEED = PROTOCOL['seed']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def raw(root):
    return pl.read_parquet(sorted((root / 'impressions').glob('*.parquet')))


def graph():
    columns = ['feed_id', 'user_id', 'timestamp', 'history__item_id', 'history__category_id']
    data = pl.read_parquet(sorted((RAW_TRAIN / 'impressions').glob('*.parquet')), columns=columns)
    assert data['timestamp'].max() < 1790024448
    pair_arrays, users = [], []
    transition = np.zeros((128, 128), dtype=np.int64)
    second = np.zeros((128, 128, 128), dtype=np.int64)
    for row in data.iter_rows(named=True):
        ids = np.asarray(row['history__item_id'][:32], dtype=np.uint64)
        a, b = ids[1:], ids[:-1]
        mask = (a > 0) & (b > 0) & (a != b)
        pairs = (np.minimum(a[mask], b[mask]) << np.uint64(32)) | np.maximum(a[mask], b[mask])
        pair_arrays.append(pairs)
        user = row['user_id'] if row['user_id'] > 0 else -row['feed_id']-1
        users.append(np.full(len(pairs), user, dtype=np.int64))
        cats = np.asarray(row['history__category_id'][:64], dtype=np.int64)
        if len(cats) > 1:
            valid = (cats[:-1] > 0) & (cats[1:] > 0)
            np.add.at(transition, (cats[1:][valid], cats[:-1][valid]), 1)
        if len(cats) > 2:
            valid = (cats[:-2] > 0) & (cats[1:-1] > 0) & (cats[2:] > 0)
            np.add.at(second, (cats[2:][valid], cats[1:-1][valid], cats[:-2][valid]), 1)
    edges = pl.DataFrame({'pair': np.concatenate(pair_arrays), 'user': np.concatenate(users)})
    edges = edges.unique().group_by('pair').len().sort('pair')
    keys = edges['pair'].to_numpy()
    counts = edges['len'].to_numpy().astype(np.float64)
    low, high = keys >> np.uint64(32), keys & np.uint64(2**32 - 1)
    nodes, inverse = np.unique(np.r_[low, high], return_inverse=True)
    degree = np.bincount(inverse, weights=np.r_[counts, counts])
    weights = counts / np.sqrt(degree[inverse[:len(keys)]] * degree[inverse[len(keys):]])
    marginal = transition.sum(axis=0).astype(np.float64) + 1
    marginal /= marginal.sum()
    first_prob = (transition + 20 * marginal) / (transition.sum(axis=1, keepdims=True) + 20)
    second_prob = (second + 20 * first_prob[None]) / (second.sum(axis=2, keepdims=True) + 20)
    info = {'feeds': data.height, 'distinct_users': data['user_id'].n_unique(),
            'max_timestamp': data['timestamp'].max(), 'distinct_item_edges': len(keys),
            'nodes': len(nodes), 'category_transition_events': int(transition.sum()),
            'category_secondorder_events': int(second.sum()),
            'training_targets_used': False, 'item_edges_deduplicated_by_user': True,
            'raw_shards': [{'name': p.name, 'sha256': digest(p)}
                           for p in sorted((RAW_TRAIN / 'impressions').glob('*.parquet'))]}
    save_json(HERE / 'graph_provenance.json', info)
    return keys, weights, first_prob / marginal, second_prob / marginal


def embeddings(root):
    directory = root / 'item_embeddings' if (root / 'item_embeddings').exists() else root
    meta = json.loads((directory / 'data.meta').read_text())
    return np.memmap(directory / 'data.memmap', dtype=meta['dtype'], mode='r', shape=tuple(meta['shape']))


def units(table, index):
    index = np.asarray(index, dtype=np.int64)
    out = np.asarray(table[np.maximum(index, 0)], dtype=np.float32)
    out[index < 0] = 0
    norms = np.linalg.norm(out, axis=1)
    return out / np.maximum(norms[:, None], 1e-8)


def per_feed(row, table, graphs):
    ids = np.asarray(row['item_id'], dtype=np.uint64)
    cats = np.asarray(row['category_id'], dtype=np.int64)
    hids = np.asarray(row['history__item_id'][:64], dtype=np.uint64)
    hcats = np.asarray(row['history__category_id'][:64], dtype=np.int64)
    types = np.asarray(row['history__event_type'][:64], dtype=np.int64)
    sources = np.asarray(row['history__event_source'][:64], dtype=np.int64)
    hlen = len(hids)
    features = np.zeros((len(ids), len(NAMES) - 2), dtype=np.float32)
    if hlen:
        _, unique = np.unique(hids, return_index=True)
        cat_unique = np.bincount(hcats[unique], minlength=128) / len(unique)
        features[:, 0] = cat_unique[cats]
        recent = np.bincount(hcats[:8], minlength=128) / min(8, hlen)
        older = np.bincount(hcats[8:], minlength=128) / max(hlen - 8, 1)
        features[:, 1] = recent[cats] - older[cats]
        joint = np.bincount(hcats * 16 + types, minlength=128*16).reshape(128, 16)
        probability = joint / np.maximum(joint.sum(axis=1, keepdims=True), 1)
        entropy = -(probability * np.log(np.maximum(probability, 1e-12))).sum(axis=1)
        features[:, 2] = entropy[cats]
        decay = np.exp2(-np.arange(hlen) / 16)
        for j, (values, code) in enumerate([(sources, 0), (sources, 1), (sources, 2),
                                           (types, 1), (types, 2), (types, 3)], start=3):
            mask = values == code
            mass = np.bincount(hcats[mask], weights=decay[mask], minlength=128)
            features[:, j] = mass[cats] / (decay[mask].sum() + 1)
        for item in np.unique(ids):
            occurrences = np.flatnonzero(hids == item)
            if item and len(occurrences) > 1:
                features[ids == item, 9] = 1 / (1 + occurrences[1] - occurrences[0])
    items = units(table, row['item_id__embedding_idx'])
    hist = units(table, row['history__item_id__embedding_idx'][:64])
    if hlen:
        similarities = items @ hist.T
        features[:, 10] = similarities[:, :8].mean(axis=1) - (
            similarities[:, 8:].mean(axis=1) if hlen > 8 else 0)
        features[:, 11] = similarities[:, unique].max(axis=1)
    if len(ids) > 1:
        similarity = items @ items.T
        np.fill_diagonal(similarity, -2)
        k = min(5, len(ids)-1)
        features[:, 12] = np.partition(similarity, -k, axis=1)[:, -k:].mean(axis=1)
        features[:, 13] = similarity.max(axis=1)
    edge_keys, edge_values, first, second = graphs
    if hlen:
        a, b = np.broadcast_arrays(ids[:, None], hids[:8][None])
        pairs = (np.minimum(a, b) << np.uint64(32)) | np.maximum(a, b)
        index = np.searchsorted(edge_keys, pairs)
        found = (index < len(edge_keys)) & (edge_keys[np.minimum(index, len(edge_keys)-1)] == pairs)
        found &= (a != b) & (a > 0) & (b > 0)
        weights = np.where(found, edge_values[np.minimum(index, len(edge_keys)-1)], 0)
        features[:, 14] = weights.max(axis=1)
        features[:, 15] = np.log(np.maximum(first[hcats[0], cats], 1e-8))
        if hlen > 1:
            features[:, 16] = np.log(np.maximum(second[hcats[1], hcats[0], cats], 1e-8))
    return features


def calculate_features(data, table, graphs):
    arrays = []
    for i, row in enumerate(data.iter_rows(named=True)):
        arrays.append(per_feed(row, table, graphs))
        if (i+1) % 2000 == 0:
            print(json.dumps({'features_feeds': i+1, 'total': data.height}), flush=True)
    features = np.concatenate(arrays)
    keys = data.select('feed_id', 'item_id', 'category_id').explode('item_id', 'category_id')
    return keys.hstack(pl.DataFrame(features, schema=NAMES[:-2]))


def bh(p):
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    return np.minimum(result, 1)


def score_matched(frame, same_category):
    values, users, feed_ids, splits, matched = [], [], [], [], []
    cols = ['feed_id', 'user_id', 'tuning', 'category_id', 'target', 'score', *NAMES]
    for chunk in frame.select(cols).partition_by('feed_id', maintain_order=True):
        score = rankdata(chunk['score'].to_numpy().astype(np.float64), method='average') / len(chunk)
        order = np.argsort(score, kind='stable')
        score = score[order]
        y = chunk['target'].to_numpy()[order]
        cats = chunk['category_id'].to_numpy()[order]
        raw_x = chunk.select(NAMES).to_numpy().astype(np.float64)[order]
        x = np.stack([rankdata(column, method='average') / len(score) for column in raw_x.T], axis=1)
        contrasts = []
        for p in np.flatnonzero(y):
            eligible = (y == 0) & ((cats == cats[p]) if same_category else True)
            left = np.flatnonzero(eligible & (score < score[p]) & (np.arange(len(y)) >= p-20))
            right = np.flatnonzero(eligible & (score > score[p]) & (np.arange(len(y)) <= p+20))
            if not len(left) or not len(right):
                continue
            lo, hi = left[-1], right[0]
            fraction = (score[p]-score[lo]) / (score[hi]-score[lo])
            control = x[lo] + fraction * (x[hi] - x[lo])
            assert abs(score[p]-(score[lo]*(1-fraction)+score[hi]*fraction)) < 1e-4
            residual = x[p]-control
            residual[np.abs(residual) < 1e-12] = 0
            contrasts.append(residual)
        if contrasts:
            values.append(np.mean(contrasts, axis=0))
            user = chunk['user_id'][0]
            users.append(user if user > 0 else -chunk['feed_id'][0]-1)
            feed_ids.append(chunk['feed_id'][0])
            splits.append(chunk['tuning'][0])
            matched.append(len(contrasts))
    return np.asarray(values), np.asarray(users), np.asarray(feed_ids), np.asarray(splits), np.asarray(matched)


def inference(values, users):
    unique, reverse = np.unique(users, return_inverse=True)
    counts = np.bincount(reverse)
    sums = np.zeros((len(unique), values.shape[1]))
    np.add.at(sums, reverse, values)
    effect = values.mean(axis=0)
    rng = np.random.default_rng(SEED)
    bootstrap = []
    for _ in range(2000):
        draw = rng.integers(0, len(unique), len(unique))
        bootstrap.append(sums[draw].sum(axis=0) / counts[draw].sum())
    interval = np.quantile(bootstrap, [.025, .975], axis=0)
    extremes = np.zeros(values.shape[1], dtype=np.int64)
    # Chunking bounds memory and preserves the stated Monte Carlo count.
    for start in range(0, 9999, 100):
        n = min(100, 9999-start)
        signs = rng.integers(0, 2, (n, len(unique)), dtype=np.int8).astype(np.float64)*2-1
        null = signs @ sums / len(values)
        extremes += (np.abs(null) >= np.abs(effect)[None]-1e-15).sum(axis=0)
    p = (extremes+1)/10000
    return effect, interval, p, bh(p), len(unique)


def main():
    started = time.monotonic()
    graphs = graph()
    print('Past-only graphs built', flush=True)
    predictions = pl.read_parquet(PREDICTIONS)
    rows = raw(RAW_VAL).join(predictions.select('feed_id').unique(), on='feed_id', how='semi').sort('feed_id')
    frame = calculate_features(rows, embeddings(RAW_VAL), graphs)
    frame = frame.join(rows.select('feed_id', 'user_id', 'timestamp'), on='feed_id', validate='m:1')
    frame = frame.join(predictions, on=['feed_id','item_id'], validate='1:1')
    tree = pl.read_parquet(TREE).select('feed_id', 'item_id', pl.col('ordinal').alias('existing_tree_rank'))
    old = pl.read_parquet(sorted((BASE/'prep-r01-output/features/val').glob('*.parquet')),
                          columns=['feed_id','item_id','embedding_dot'])
    frame = frame.join(tree, on=['feed_id','item_id'], validate='1:1').join(
        old.rename({'embedding_dot':'existing_embedding_dot'}), on=['feed_id','item_id'], validate='1:1')
    assert frame.height == predictions.height
    assert frame.select(pl.col(NAMES).is_finite().all()).to_numpy().all()
    frame.write_parquet(HERE / 'screening_features.parquet', compression='zstd')
    tables = []
    for same_category in (False, True):
        values, users, feeds, tuning, matched = score_matched(frame, same_category)
        for split, mask in [('discovery_tune', tuning), ('replication_late', ~tuning)]:
            effect, ci, p, q, clusters = inference(values[mask], users[mask])
            for i, name in enumerate(NAMES):
                tables.append({'feature':name, 'same_category':same_category, 'split':split,
                               'effect_rank_percentile':float(effect[i]),
                               'ci95_low':float(ci[0,i]), 'ci95_high':float(ci[1,i]),
                               'p_signflip':float(p[i]), 'q_bh':float(q[i]),
                               'eligible_feeds':int(mask.sum()), 'user_clusters':clusters,
                               'matched_positives':int(matched[mask].sum()),
                               'nonzero_contrast_feeds':int((np.abs(values[mask,i])>1e-12).sum())})
            print(json.dumps({'split':split,'same_category':same_category,'feeds':int(mask.sum()),
                              'q_below_05':int((q<=.05).sum())}), flush=True)
    result = pl.DataFrame(tables)
    result.write_csv(HERE / 'statistics.csv')
    coverage = []
    for name in NAMES:
        for split in (True, False):
            part = frame.filter(pl.col('tuning')==split)
            cov = part.group_by('feed_id').agg(pl.col(name).n_unique().alias('n'))
            coverage.append({'feature':name,'split':'discovery_tune' if split else 'replication_late',
                             'nonzero_candidate_fraction':float((part[name]!=0).mean()),
                             'variable_feed_fraction':float((cov['n']>1).mean())})
    pl.DataFrame(coverage).write_csv(HERE / 'coverage.csv')
    selected=[]
    for same_category in (False,True):
        for name in NAMES:
            pair = result.filter((pl.col('feature')==name)&(pl.col('same_category')==same_category))
            if pair.height==2 and (pair['q_bh']<=.05).all() and np.prod(np.sign(pair['effect_rank_percentile'].to_numpy()))>0:
                selected.append({'feature':name,'same_category':same_category})
    report = {'state':'completed_exploratory_only','protocol_sha256':digest(HERE/'protocol_exploratory_v2.json'),
              'source_sha256':digest(Path(__file__)), 'nn_predictions_sha256':digest(PREDICTIONS),
              'rows':frame.height,'feeds':rows.height,'no_models_trained':True,
              'tests_per_family':len(NAMES),'replicated_residual_associations':selected,'statistics':tables,
              'elapsed_s':round(time.monotonic()-started,2),
              'limitations':PROTOCOL['limitations']}
    save_json(HERE/'exploratory_residuals.json',report)
    print(json.dumps({'selected':selected,'elapsed_s':report['elapsed_s']}),flush=True)


if __name__=='__main__':
    main()
