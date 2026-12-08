"""Verify both frozen readout inputs and replay the saved held-slice rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.cross_seed_latents import measure as pilot


def verify(view_dir, cache, output, report_path):
    report = json.loads(report_path.read_text())
    if report['protocol_sha256'] != pilot.digest(pilot.HERE / 'protocol.json'):
        raise ValueError('Original experiment protocol changed')
    checkpoint_paths = (pilot.SEED666, pilot.SEED42)
    if report['checkpoint_sha256'] != [pilot.digest(path) for path in checkpoint_paths]:
        raise ValueError('Original production checkpoint changed')
    raw, metadata, hidden = pilot.input_views(view_dir, cache)
    for features, keys, checkpoint in zip(
        hidden, (cache / 'validation.parquet', view_dir / 'seed42-keys.parquet'), checkpoint_paths,
    ):
        chosen = np.linspace(0, len(features) - 1, 1024, dtype=int)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
        expected_score = pl.read_parquet(keys, columns=['raw'])['raw'].to_numpy()
        actual = features[chosen] @ state['head.6.weight'].numpy().ravel() + state['head.6.bias'].numpy()
        np.testing.assert_allclose(actual, expected_score[chosen], atol=2e-6, rtol=0)

    _, counts = np.unique(raw['feed_id'], return_counts=True)
    fit = metadata['timestamp'].to_numpy() <= pilot.FIT_END
    held = np.repeat(~fit, counts)
    baseline = pl.read_parquet(pilot.R02 / 'ensemble-validation.parquet').sort(pilot.KEYS)
    expected = raw.filter(pl.Series(held)).select(*pilot.KEYS, 'target')
    if (len(expected) != 662210 or expected.select(pl.struct(pilot.KEYS).n_unique()).item() != len(expected)
            or not expected.equals(baseline.select(*pilot.KEYS, 'target'))):
        raise ValueError('Official held key or label population changed')

    predictions_path = output / 'held-scores.parquet'
    if report['logits_sha256'] != pilot.digest(predictions_path):
        raise ValueError('Held prediction hash changed')
    predictions = pl.read_parquet(predictions_path)
    if not predictions.select(*pilot.KEYS, 'target').equals(expected):
        raise ValueError('Held predictions do not match official keys and labels')

    original = np.zeros(len(raw), dtype=np.float32)
    original[held] = baseline['score'].to_numpy()
    reconstructed, metrics = pilot.assess(
        raw, metadata, counts, fit, original, {name: predictions[name].to_numpy() for name in pilot.ARMS},
    )
    if not reconstructed.equals(predictions) or metrics != report['validation']:
        raise ValueError('Paired metrics or confidence intervals changed')
    print('Verified both source readouts and reproduced every paired interval on 662,210 exact official pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=pilot.CACHE)
    parser.add_argument('--report', type=Path, help='Optional archived report instead of report.json in the output')
    args = parser.parse_args()
    verify(args.view_dir, args.cache, args.output_dir, args.report or args.output_dir / 'report.json')
