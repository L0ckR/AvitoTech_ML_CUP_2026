"""Compare E125 candidate-density features against the released 111-feature FDX-prior tree."""
from pathlib import Path

import numpy as np
import polars as pl

from ..full_graph import pool
from . import refine_tree, tree


DENSITY = ['e125_density_share_0', 'e125_density_share_1', 'e125_density_share_2',
           'e125_density_share_3', 'e125_density_soft', 'e125_density_category_share']
INPUTS = tree.CACHE / 'e125-density'
OUTPUT = tree.CACHE / 'e125_density_tree'
PARENT = tree.CACHE / 'fdx-refine-20pct/prior-tree'


def design(args, split):
    frame, experts, adapted, bounds, matrix, names, student, weights, identity, source = refine_tree.design(args, split)
    selection = refine_tree.read(args.parent / 'selection.json')
    expected_source = (selection['source'] if split == 'val'
                       else refine_tree.read(args.parent / 'submission.json')['test_source'])
    if names != selection['feature_names'] or len(names) != 111 or source != expected_source:
        raise ValueError(f'The {split} parent features differ from the 111-feature release')
    path = INPUTS / f'{split}.parquet'
    density = tree.exact_features(frame.select(pool.KEYS), pl.read_parquet(path, columns=[*pool.KEYS, *DENSITY]))
    values = density.select(DENSITY).to_numpy().astype('f4', copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite E125 density features on {split}')
    source = dict(source, e125_density_sha256=pool.digest(path), density_tree_code_sha256=pool.digest(Path(__file__)))
    return (frame, experts, adapted, bounds, np.column_stack((matrix, values)), [*names, *DENSITY],
            student, weights, identity, source)


def prior_tree(folder, stage):
    if stage == 'test':
        report = refine_tree.read(folder / 'submission.json')['verification']
        return dict(path=folder / 'test.parquet', sha256=report['raw_prediction_sha256'])
    report = refine_tree.read(folder / f'{stage}.json')
    parent = dict(path=folder / f'{stage}.parquet', sha256=report['score_sha256'],
                  scores={k: v['refined'] for k, v in report['waves'].items()})
    if stage == 'temporal':
        parent['train_sha256'] = report['selection']['training_feeds_sha256']
    else:
        parent['folds'] = report['folds']
    return parent


if __name__ == '__main__':
    refine_tree.run(refine_tree.options(PARENT, OUTPUT), feature_design=design, reference=prior_tree)
