"""Replay one fixed combination of the archived production-only forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.scale_attribution import measure as base

HERE = Path(__file__).resolve().parent
SOURCES = ('r02_ensemble', 'density_control_P', 'event_broad_P')


def evaluate(logits_path):
    report = json.loads((HERE / 'results.json').read_text())
    raw_sha = base.digest(logits_path)
    if raw_sha != report['raw_scores_sha256']:
        raise ValueError('Expected the pinned scale attribution logits')
    metadata, truth = base.official_inputs()
    scores = pl.read_parquet(logits_path)
    if not scores.select(*truth.columns).equals(truth):
        raise ValueError('Saved scores do not share the exact official keys and labels')
    feed, item, label = (truth[k].to_numpy() for k in (*base.KEYS, 'target'))
    ids, sizes = np.unique(feed, return_counts=True)
    np.testing.assert_array_equal(ids, metadata['feed_id'])
    sid = pl.read_parquet(base.SID).sort('feed_id')
    np.testing.assert_array_equal(ids, sid['feed_id'])
    keep_sid = (51 <= sizes) & (sizes <= 119)

    source_ranks = [base.ordinal(feed, item, scores[name].to_numpy()) for name in SOURCES]
    r02, density, broad = source_ranks
    original = base.per_feed_ndcg(feed, label, r02)[1]
    np.testing.assert_allclose(original, sid['r02'], rtol=0, atol=1e-12)
    incumbent = np.where(keep_sid, sid['deployment_behavioral'], original)
    mixed = {
        'paired_production': 6 * r02 + density + broad,
        'density_only': 3 * r02 + density,
        'broad_only': 3 * r02 + broad,
    }
    metrics = {'incumbent': incumbent}
    for name, score in mixed.items():
        reassigned = base.per_feed_ndcg(feed, label, base.ordinal(feed, item, score))[1]
        metrics[name] = np.where(keep_sid, incumbent, reassigned)
    users = metadata['user_id'].to_numpy()
    clusters = np.where(users > 0, users, -ids - 1)
    early = metadata['timestamp'].to_numpy() <= base.TUNE_END
    pairs = [(name, 'incumbent') for name in mixed] + [
        ('paired_production', 'density_only'), ('paired_production', 'broad_only'),
    ]
    results = {}
    for split, active in [('early', early), ('late', ~early)]:
        results[split] = {
            'feeds': int(active.sum()), 'sid_feeds': int((active & keep_sid).sum()),
            'ndcg': {name: float(x[active].mean()) for name, x in metrics.items()},
            'paired': {
                f'{a}_vs_{b}': base.paired_bootstrap((metrics[a] - metrics[b])[active], clusters[active])
                for a, b in pairs
            },
        }
    return {
        'protocol_sha256': base.digest(HERE / 'p-ensemble-protocol.json'),
        'score_sha256': raw_sha, 'candidate_rows': len(truth), 'results': results,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.logits)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
