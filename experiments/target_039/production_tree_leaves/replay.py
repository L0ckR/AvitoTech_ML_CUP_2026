"""Verify the archived tree-path results from saved candidate scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.production_tree_leaves import measure as pilot


def verify(output, report_path):
    report = json.loads(report_path.read_text())
    if (report['tree_p_sha256'] != pilot.digest(pilot.MODEL)
            or report['r02_p_sha256'] != pilot.digest(pilot.ANCHOR)
            or report['protocol_sha256'] != pilot.digest(pilot.HERE / 'protocol.json')):
        raise ValueError('Original tree, production r02 checkpoint, or protocol changed')
    scores_path = output / 'held-scores.parquet'
    if report['held_scores_sha256'] != pilot.digest(scores_path):
        raise ValueError('Saved held predictions changed')

    source = pl.scan_parquet(sorted((pilot.VAL / 'impressions').glob('*.parquet')))
    metadata = source.select('feed_id', 'user_id', 'timestamp').sort('feed_id').collect()
    truth = source.select(*pilot.KEYS, 'target').explode('item_id', 'target').sort(pilot.KEYS).collect()
    ids, counts = np.unique(truth['feed_id'], return_counts=True)
    np.testing.assert_array_equal(ids, metadata['feed_id'])
    hold = metadata['timestamp'].to_numpy() > pilot.FIT_END
    held_rows = np.repeat(hold, counts)
    expected = truth.filter(pl.Series(held_rows))
    if expected.height != 662210 or expected.select(pl.struct(pilot.KEYS).n_unique()).item() != expected.height:
        raise ValueError('The official held candidate population changed')

    predictions = pl.read_parquet(scores_path)
    reference = pl.read_parquet(pilot.R02 / 'ensemble-validation.parquet').sort(pilot.KEYS)
    for frame in (predictions, reference):
        if not frame.select(*pilot.KEYS, 'target').equals(expected):
            raise ValueError('Prediction keys or labels differ from official validation')
    initial = np.zeros(len(truth), dtype=np.float32)
    initial[held_rows] = reference['score'].to_numpy()
    reconstructed, metrics = pilot.evaluate(
        truth, metadata, hold, counts, initial, {name: predictions[name].to_numpy() for name in pilot.ARMS},
    )
    if not reconstructed.equals(predictions) or metrics != report['validation']:
        raise ValueError('Saved metrics or confidence intervals did not reproduce')
    if any(a['updates'] != 354 for a in report['training'].values()):
        raise ValueError('Actual complete-feed update budget differs from the protocol')
    print('Confirmed every paired interval and all 662,210 exact official keys and labels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Optional archived report instead of report.json in the output')
    args = parser.parse_args()
    verify(args.output_dir, args.report or args.output_dir / 'report.json')
