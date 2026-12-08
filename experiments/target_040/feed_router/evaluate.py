"""Predict full-feed NDCG advantages from observable slate and history summaries."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
SOURCE = EXPERIMENTS / 'target_039/large_signal_search'
RANKER = SOURCE / 'retrieved_history_ranker'
AVERAGE = RANKER / 'weight_average'
SEGMENTS = EXPERIMENTS / 'sid_next_item/segments'
OUTCOMES = AVERAGE / 'segment_gap/per-feed.parquet'
RELEASES = {
    'issued_swa512': AVERAGE / 'submission-graph-mean-pool-512.parquet',
    'issued_FT200': RANKER / 'grouped_adaptation/submission-graph200-fullft-temporal.parquet',
    'issued_graph200': AVERAGE / 'submission-graph-pool-200.parquet',
    'public_kernel': SOURCE / 'slate_kernel_projection/submission-covisits-kernel-conditional-pairs.parquet',
}
FEATURES = ['history_size', 'slate_size', 'history_valid_8', 'history_valid_32',
            'history_sid_diversity', 'history_coarse_concentration', 'slate_full_overlap',
            'slate_coarse_overlap', 'slate_sid_collision', 'slate_item_overlap']
KEYS = ['feed_id', 'item_id']


def digest(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def fit_router(fit):
    columns, cuts = [], []
    for name in FEATURES:
        x = fit[name].to_numpy()
        for cut in np.unique(np.quantile(x, [.25, .5, .75])):
            mask = x > cut
            if mask.all() or not mask.any():
                continue
            cuts.append({'feature': name, 'threshold': float(cut), 'mean': float(mask.mean())})
            columns.append(mask - mask.mean())
    matrix = np.column_stack(columns)
    ndcg = fit.select(list(RELEASES)).to_numpy()
    gain = ndcg - ndcg[:, [0]]
    prior = gain.mean(axis=0)
    penalty = 250 * np.eye(len(cuts))
    weights = np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ (gain - prior))
    return {'cuts': cuts, 'weights': weights.tolist(), 'prior': prior.tolist(),
            'models': list(RELEASES), 'ridge': 250}


def choose(features, router):
    if not np.isfinite(features.select(FEATURES).to_numpy()).all():
        raise ValueError('Nonfinite observable routing input')
    columns = [(features[c['feature']].to_numpy() > c['threshold']) - c['mean'] for c in router['cuts']]
    gains = np.column_stack(columns) @ np.array(router['weights']) + router['prior']
    return gains.argmax(axis=1)


def counts(index):
    return dict(zip(RELEASES, np.bincount(index, minlength=len(RELEASES)).tolist(), strict=True))


def bootstrap(delta, users):
    _, index = np.unique(users, return_inverse=True)
    sums, sizes = np.bincount(index, weights=delta), np.bincount(index)
    rng = np.random.default_rng(26040)
    means = []
    for _ in range(40):
        draw = rng.integers(len(sums), size=(100, len(sums)))
        means.extend(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    return np.quantile(means, [.025, .975]).tolist()


def measure(frame, router):
    ndcg = frame.select(list(RELEASES)).to_numpy()
    if not np.isfinite(ndcg).all() or (ndcg < 0).any() or (ndcg > 1).any():
        raise ValueError('Unexpected full-feed NDCG')
    idx = choose(frame.select(FEATURES), router)
    actual = ndcg[np.arange(len(idx)), idx]
    delta = actual - ndcg[:, 0]
    oracle = ndcg.max(axis=1)
    return {'feeds': len(frame), 'unique_user_clusters': frame['user_cluster'].n_unique(),
            'fixed_models': dict(zip(RELEASES, ndcg.mean(axis=0).tolist(), strict=True)),
            'router': float(actual.mean()), 'router_vs_swa512': float(delta.mean()),
            'delta_95ci': bootstrap(delta, frame['user_cluster'].to_numpy()),
            'chosen_counts': counts(idx), 'feeds_helped': int(np.sum(delta > 0)),
            'feeds_hurt': int(np.sum(delta < 0)), 'label_oracle': float(oracle.mean()),
            'label_oracle_vs_swa512': float((oracle - ndcg[:, 0]).mean())}


def test_inference(test, router, release):
    idx = choose(test.select(FEATURES), router)
    roster = test.select('feed_id').with_columns(pl.Series('choice', idx))
    checks = json.loads((RANKER / 'grouped_adaptation/temporal-test-verified.json').read_text())['files_sha256']
    swa = json.loads((AVERAGE / 'mean512-test-verified.json').read_text())['files_sha256']['submission']
    expected_hashes = [swa, checks['submission'], checks['issued200'], checks['public_parent']]
    frame = None
    receipts = {}
    for i, ((name, path), expected) in enumerate(zip(RELEASES.items(), expected_hashes, strict=True)):
        receipts[name] = digest(path)
        if receipts[name] != expected:
            raise ValueError(f'Input file checksum changed for {name}')
        member = pl.read_parquet(path)
        if frame is None:
            frame = member.join(roster, on='feed_id', how='left', validate='m:1', maintain_order='left')
            if frame['choice'].null_count() or frame['feed_id'].n_unique() != len(roster) or len(frame) != 2_904_806:
                raise ValueError('Testing slate roster mismatch')
            selected = frame['score'].to_numpy().copy()
            raw_choice = frame['choice'].to_numpy()
        else:
            if not frame.select(KEYS).equals(member.select(KEYS)):
                raise ValueError(f'Candidate keys/order changed in {name}')
            mask = raw_choice == i
            selected[mask] = member['score'].to_numpy()[mask]
    if not np.isfinite(selected).all():
        raise ValueError('Nonfinite selected score')
    report = {'feeds': len(roster), 'rows': len(frame), 'chosen_counts': counts(idx), 'source_sha256': receipts,
              'output': None}
    if release:
        path = HERE / 'submission-history-slate-router.parquet'
        submission = frame.select(KEYS).with_columns(pl.Series('score', selected))
        submission.write_parquet(path, compression='zstd')
        if not submission.equals(pl.read_parquet(path)):
            raise ValueError('Output changed on disk')
        report.update(output=path.name, sha256=digest(path))
    return report


def main():
    evidence = json.loads((AVERAGE / 'segment_gap/comparison.json').read_text())
    if digest(OUTCOMES) != evidence['per_feed_evidence_sha']:
        raise ValueError('Reference metric table changed')
    outcomes = pl.read_parquet(OUTCOMES, columns=['feed_id', 'early', 'late', *RELEASES])
    meta = pl.read_parquet(SEGMENTS / 'history-val.parquet', columns=['feed_id', 'timestamp', 'user_id', 'user_cluster', *FEATURES])
    table = meta.join(outcomes, on='feed_id', validate='1:1')
    early, late = table.filter('early'), table.filter('late')
    if (len(early), len(late), len(table)) != (2069, 4811, 6880) or early['timestamp'].max() >= late['timestamp'].min():
        raise ValueError('Unexpected chronological split')
    fit = early.filter(~pl.col('user_id').is_in(late['user_id'].filter(late['user_id'] > 0).unique().implode()))
    router = fit_router(fit)
    (HERE / 'router.json').write_text(json.dumps(router, indent=2, allow_nan=False) + '\n')
    fit_result, held = measure(fit, router), measure(late, router)
    test = pl.read_parquet(SEGMENTS / 'history-test.parquet', columns=['feed_id', *FEATURES])
    publish = held['delta_95ci'][0] > 0 and held['router_vs_swa512'] > 0
    results = {'per_feed_evidence_sha256': digest(OUTCOMES), 'protocol_sha256': digest(HERE / 'protocol.md'),
               'excluded_overlapping_fit_feeds': len(early) - len(fit), 'fit_max_timestamp': str(fit['timestamp'].max()),
               'evaluation_min_timestamp': str(late['timestamp'].min()), 'fit': fit_result, 'later': held,
               'test': test_inference(test, router, publish)}
    (HERE / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(json.dumps(held))


if __name__ == '__main__':
    main()
