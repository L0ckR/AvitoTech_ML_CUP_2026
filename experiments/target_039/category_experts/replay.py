"""Verify stored category-expert scores against the official validation rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.category_experts.measure import ARCHIVE, ARMS, FIT_END, HERE, KEYS, SID, TUNE_END, VALIDATION


def verify(workdir, report_path, production_scores):
    held = pl.scan_parquet(sorted(VALIDATION.glob('*.parquet'))).filter(pl.col('timestamp') > FIT_END)
    truth = (held.select(*KEYS, 'target').explode('item_id', 'target')
             .with_columns(pl.col(*KEYS).cast(pl.Int64)).sort(KEYS).collect())
    metadata = held.select('feed_id', 'user_id', 'timestamp').sort('feed_id').collect()
    if len(truth) != 662210 or truth.select(pl.struct(KEYS).n_unique()).item() != len(truth):
        raise ValueError('The official validation population changed')

    raw_file = workdir / 'held-scores.parquet'
    report = json.loads(report_path.read_text())
    if report['held_scores_sha256'] != digest(raw_file) or report['protocol_sha256'] != digest(HERE / 'protocol.json'):
        raise ValueError('Saved scores or protocol do not match the report')
    raw = pl.read_parquet(raw_file)
    r02 = pl.read_parquet(ARCHIVE / 'ensemble-validation.parquet').sort(KEYS).with_columns(pl.col(*KEYS).cast(pl.Int64))
    frozen = pl.read_parquet(production_scores).sort(KEYS)
    for scores in (raw, r02, frozen):
        if not scores.select(*KEYS, 'target').equals(truth):
            raise ValueError('Saved score rows do not match official held keys and labels')

    feed, item, labels = (truth[k].to_numpy() for k in (*KEYS, 'target'))
    ids, widths = np.unique(feed, return_counts=True)
    np.testing.assert_array_equal(ids, metadata['feed_id'])
    known_sid = pl.read_parquet(SID).sort('feed_id')
    np.testing.assert_array_equal(ids, known_sid['feed_id'])
    r02_rank = ordinal(feed, item, r02['score'].to_numpy())
    score_r02 = per_feed_ndcg(feed, labels, r02_rank)[1]
    np.testing.assert_allclose(score_r02, known_sid['r02'], rtol=0, atol=1e-12)
    gate = (51 <= widths) & (widths <= 119)
    incumbent = np.where(gate, known_sid['deployment_behavioral'], score_r02)
    metrics = {
        'incumbent': incumbent,
        'r02': score_r02,
        'frozen': per_feed_ndcg(feed, labels, ordinal(feed, item, frozen['p'].to_numpy()))[1],
    }
    for name in ARMS:
        rank = ordinal(feed, item, raw[name].to_numpy())
        metrics[name] = per_feed_ndcg(feed, labels, rank)[1]
        mixture = per_feed_ndcg(feed, labels, ordinal(feed, item, 3 * r02_rank + rank))[1]
        metrics[f'sid_{name}'] = np.where(gate, incumbent, mixture)
    users = metadata['user_id'].to_numpy()
    clusters = np.where(users > 0, users, -ids - 1)
    early = metadata['timestamp'].to_numpy() <= TUNE_END

    additional = {}
    for wave, selected in [('early', early), ('late', ~early)]:
        expected = report['R_validation'][wave]
        for name, scores in metrics.items():
            np.testing.assert_allclose(scores[selected].mean(), expected['ndcg'][name], atol=1e-12, rtol=0)
        for name, stats in expected['paired'].items():
            left, right = name.split('_vs_')
            delta = (metrics[left] - metrics[right])[selected]
            if paired_bootstrap(delta, clusters[selected]) != stats:
                raise ValueError(f'Paired interval differs for {wave}/{name}')
        shared_difference = (metrics['sid_shared'] - incumbent)[selected]
        additional[wave] = {'sid_shared_vs_incumbent': paired_bootstrap(shared_difference, clusters[selected])}

    print('Reproduced all reported effects and every paired interval on 662,210 exact official keys.')
    return additional


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory containing saved held scores')
    parser.add_argument('--report', type=Path, help='Optional reference report to verify instead')
    parser.add_argument('--production-scores', type=Path, default=Path('/tmp/avito-checkpoint-bridge-039/raw-validation.parquet'))
    args = parser.parse_args()
    report = args.report or args.output_dir / 'report.json'
    context = verify(args.output_dir, report, args.production_scores)
    (args.output_dir / 'shared-context.json').write_text(json.dumps(context, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
