"""Recalculate the saved slate-style results on the official held-out keys."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from experiments.target_039.slate_style_transfer import measure as study

KEYS = ('feed_id', 'item_id', 'target')


def verify(run, report_path):
    report = json.loads(report_path.read_text())
    if report['protocol_sha256'] != study.digest(study.HERE / 'protocol.json'):
        raise ValueError('The fixed experiment protocol changed')
    if report['source_checkpoint_sha256'] != study.digest(study.ANCHOR):
        raise ValueError('The starting r02 checkpoint changed')

    source = pl.scan_parquet(sorted((study.VAL / 'impressions').glob('*.parquet')))
    expected = (source.filter(pl.col('timestamp') > study.FIT_END).select(*KEYS)
                .explode('item_id', 'target').sort(KEYS[:2]).collect())
    if expected.height != 662210 or expected.select(pl.struct(KEYS[:2]).n_unique()).item() != expected.height:
        raise ValueError('The official validation population changed')
    metadata = SimpleNamespace(feeds=source.select('feed_id', 'timestamp', 'user_id').collect())

    forecast = {}
    for name in study.ARMS:
        file = run / f'{name}-validation.parquet'
        if report['prediction_sha256'][name] != study.digest(file):
            raise ValueError(f'Raw prediction hash differs for {name}')
        forecast[name] = pl.read_parquet(file)
        if not forecast[name].select(*KEYS).equals(expected):
            raise ValueError(f'Official candidate keys or labels differ for {name}')

    if study.evaluate(metadata, forecast) != report['validation']:
        raise ValueError('Saved validation metrics or confidence intervals failed to reproduce')
    if set(report['production']['actual_steps'].values()) != {64} or set(report['randomized']['actual_steps'].values()) != {32}:
        raise ValueError('The actual production or randomized budget differs from the protocol')
    print(f'Reproduced all metrics and paired intervals on {expected.height:,} official candidate rows.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory containing the original raw predictions')
    parser.add_argument('--report', type=Path, help='Optional archived result instead of report.json in the run directory')
    args = parser.parse_args()
    verify(args.output_dir, args.report or args.output_dir / 'report.json')
