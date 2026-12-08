"""Use the two independent hard-label teachers only where both move a tree score in the same direction."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from neural_prepare import write_json
from ..fdx_pilot import blend
from ..full_graph.folds import save_frame
from ..swing.measure import offsets
from ..warm_adaptation.run import within_feed
from . import direct_mix20 as direct, release20 as rel, verify


WEIGHTS = (0., .125, .25, .375, .5)


def consensus(tree, student, split):
    keys = direct.native_keys(split)
    predictions = pl.DataFrame(keys, schema=verify.KEYS, orient='row')
    digests = {}
    for model in ('baseline', 'teacher'):
        values, digests[model] = blend.load_scores(student, model, split, len(keys))
        predictions = predictions.with_columns(pl.Series(model, values))
    frame = verify.prediction_columns(tree, ['score']).rename({'score': 'tree'}).sort(verify.KEYS)
    aligned = frame.join(predictions, on=verify.KEYS, how='left', validate='1:1', maintain_order='left')
    if aligned.null_count().to_numpy().any():
        raise ValueError(f'Tree and hard-label teacher keys differ on {split}')
    starts, _ = offsets(frame['feed_id'].to_numpy())
    bounds = np.r_[starts, len(frame)]
    teacher_a, teacher_b, tree_z = [within_feed(aligned[col].to_numpy(), bounds)
                                    for col in ('baseline', 'teacher', 'tree')]
    # This median changes a score only if it lies outside the interval spanned by both teachers.
    consensus_score = np.clip(tree_z, np.minimum(teacher_a, teacher_b), np.maximum(teacher_a, teacher_b))
    return frame.with_columns(pl.Series('fdx', consensus_score)), digests


def run(student, run_dir, out):
    out.mkdir(exist_ok=True, parents=True)
    tree, recipe, receipt = rel.temporal(student, run_dir)
    frame, val_hashes = consensus(tree, student, 'val')
    scope, panels = verify.roster(frame, verify.RAW)
    if scope != 'held':
        raise ValueError('Expected temporal validation predictions')
    early = panels['early'].sort(verify.KEYS)
    grid = {w: float(direct.feed_scores(early, w).mean()) for w in WEIGHTS}
    weight = max(grid, key=grid.get)
    frozen = dict(early_grid=grid, selected_weight=weight, selection_wave='early',
                  val_teacher_sha256=val_hashes, temporal_recipe_sha256=receipt,
                  promotion_rule='Positive temporal delta on both waves, followed by positive five-fold delta.')
    write_json(out / 'selection.json', frozen)
    waves = direct.evaluate_waves(panels, weight, recipe, 'fdx_logits')
    report = dict(**frozen, temporal=waves, promoted=False)
    if weight > 0 and waves['early']['delta_ndcg'] > 0 and waves['late']['delta_ndcg'] > 0:
        tree, recipe, receipt = rel.oof(student, run_dir)
        frame, oof_hashes = consensus(tree, student, 'val')
        assert oof_hashes == val_hashes
        scope, panels = verify.roster(frame, verify.RAW)
        if scope != 'all':
            raise ValueError('Expected all five held folds')
        oof = direct.evaluate_waves(panels, weight, recipe, 'selected')
        report.update(oof=oof, oof_recipe_sha256=receipt, promoted=oof['all']['delta_ndcg'] > 0)
        raw_oof = frame.select(verify.KEYS).with_columns(pl.Series('score', direct.mix(frame, weight)))
        save_frame(raw_oof, out / 'oof.parquet')
        if report['promoted']:
            test, report['test_teacher_sha256'] = consensus(run_dir / 'tree/tree-test-raw.parquet', student, 'test')
            scores = test.select(verify.KEYS).with_columns(pl.Series('score', direct.mix(test, weight)))
            report['tree_ensemble'] = direct.write_candidate(scores, out, 'submission-teacher-consensus')
            report['overlay'] = direct.overlay(student, run_dir, out, scores)
    write_json(out / 'result.json', report)
    print(f'Early grid {grid}, weight {weight}, late delta {waves["late"]["delta_ndcg"]:+.8f}, '
          f'promoted {report["promoted"]}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student', type=Path, default=rel.CACHE / 'fdx-20pct')
    parser.add_argument('--run', type=Path, default=rel.CACHE / 'fdx-transfer-20pct')
    parser.add_argument('--output', type=Path, default=rel.CACHE / 'refine-blend-consensus')
    args = parser.parse_args()
    run(args.student, args.run, args.output)
