"""Refine both hard-label teachers alongside their distilled student, then verify the pool."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl

from neural_prepare import write_json
from ..fdx_pilot import blend
from ..warm_adaptation.run import within_feed
from . import direct_mix20 as direct, release20 as rel, verify


MEMBERS = ('fdx', 'teacher', 'baseline')
EPOCHS = 4


def temporal_members(student, work):
    notes = {}
    for member in MEMBERS:
        prefix = member + '-trajectory-temporal'
        receipt = work / (prefix + '.json')
        if not receipt.exists():
            subprocess.run([sys.executable, '-m', 'experiments.target_040.fdx_pilot.adapt',
                            '--output', str(work), '--checkpoint', str(student / (member + '.pt')),
                            '--epochs', str(EPOCHS), '--trajectory', str(direct.TRAJECTORY)], check=True)
        note = rel.read_json(receipt)
        rel.checked(student / (member + '.pt'), note['checkpoint_sha256'])
        rel.checked(student / (member + '-val.npy'), note['base_scores_sha256'])
        if (note['fit_feeds'], note['held_feeds'], note['recipe']['epochs'], note['recipe']['seeds']) != (7492, 6880, EPOCHS, 1):
            raise ValueError(f'Unexpected chronological recipe for {member}')
        for split in ('val', 'test'):
            rel.checked(work / f'{prefix}-{split}.npy', note[f'{split}_sha256'])
        notes[member] = note
    return notes


def standardized_mean(scores, bounds):
    return np.mean([within_feed(values, bounds) for values in scores], axis=0, dtype=np.float64).astype('f4')


def layout(split):
    table, _, keys = blend.load_split(blend.FLAT, split, rel.read_json(blend.ALIGNMENT)[split])
    return np.r_[table['cand_off'].to_numpy(), len(keys)], keys


def select(student, run, work):
    notes = temporal_members(student, work)
    tree, tree_note, _ = rel.temporal(student, run)
    bounds, keys = layout('val')
    forecast = standardized_mean([np.load(work / f'{m}-trajectory-temporal-val.npy') for m in MEMBERS], bounds)
    previous = rel.adapted(student)
    raw, _ = blend.load_scores(student, rel.ADAPTED, 'val', len(keys), previous['val_sha256'])
    frame = direct.align(tree, keys, forecast)
    original = pl.DataFrame(keys, schema=direct.KEYS, orient='row').with_columns(pl.Series('incumbent_fdx', raw))
    frame = frame.join(original, on=direct.KEYS, how='left', validate='1:1')
    scope, panels = verify.roster(frame, verify.RAW)
    if scope != 'held':
        raise ValueError('Expected temporal evaluation')
    early = panels['early'].sort(direct.KEYS)
    grid = {w: float(direct.feed_scores(early, w).mean()) for w in direct.WEIGHTS}
    weight = max(grid, key=grid.get)
    tree_waves = direct.evaluate_waves(panels, weight, tree_note, 'fdx_logits')
    own = {k: v.with_columns(pl.col('incumbent_fdx').alias('tree')) for k, v in panels.items()}
    student_waves = direct.evaluate_waves(own, 1, None, None)
    for k in ('early', 'late'):
        np.testing.assert_allclose(student_waves[k]['tree_ndcg'], previous['waves'][k]['after'], atol=1e-10, rtol=0)
    eligible = weight > 0 and tree_waves['early']['delta_ndcg'] > 0 and tree_waves['late']['delta_ndcg'] > 0
    standalone = all(student_waves[k]['delta_ndcg'] > 0 for k in ('early', 'late'))
    decision = dict(members=list(MEMBERS), epochs=EPOCHS, early_grid=grid, weight=weight, tree=tree_waves,
                    standalone=student_waves, eligible_tree=eligible, eligible_standalone=standalone,
                    chronological_receipts={k: rel.digest(work / f'{k}-trajectory-temporal.json') for k in notes})
    write_json(work / 'selection.json', decision)
    print(f'Early grid {grid}, chosen {weight}, late tree delta {tree_waves["late"]["delta_ndcg"]:+.7f}, '
          f'late standalone delta {student_waves["late"]["delta_ndcg"]:+.7f}', flush=True)
    return decision


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student', type=Path, default=rel.CACHE / 'fdx-20pct')
    parser.add_argument('--run', type=Path, default=rel.CACHE / 'fdx-transfer-20pct')
    parser.add_argument('--work', type=Path, default=rel.CACHE / 'refine-members-20')
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    select(args.student, args.run, args.work)
