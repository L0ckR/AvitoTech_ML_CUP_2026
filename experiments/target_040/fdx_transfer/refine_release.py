"""Verify the refined tree and replace its slot in the two-stage public ensemble."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import polars as pl

from neural_prepare import write_json
from . import direct_mix20 as direct, release20 as rel, verify


def package(student, run, work, output):
    scorer, signature = verify.validation.organizer_scorer(verify.OFFICIAL_ZIP)
    selection = rel.read_json(work / 'selection.json')
    temporal = rel.read_json(work / 'temporal.json')
    if temporal['selection'] != selection:
        raise ValueError('The chronological results use a different early selection')
    if min(selection['weight'], temporal['waves']['late']['delta'], temporal['waves']['held']['delta']) <= 0:
        print(f'Chronological selection stopped the release. See {work / "temporal.json"}')
        return
    oof = rel.read_json(work / 'oof.json')
    rel.checked(work / 'selection.json', oof['selection_sha256'])
    if oof['waves']['all']['delta'] <= 0:
        print(f'The OOF comparison stopped the release. See {work / "oof.json"}')
        return
    saved = rel.read_json(work / 'submission.json')
    rel.checked(work / 'oof.parquet', saved['matching_oof'])
    rel.checked(run / 'tree/tree-oof-val.parquet', oof['parent_sha256'])
    rel.checked(run / 'tree/tree-temporal-val.parquet', selection['parent_sha256'])
    for split, proof in [('val', selection['source']), ('test', saved['test_source'])]:
        for member in ('baseline', 'teacher'):
            rel.checked(student / f'{member}-{split}.npy', proof[member])
        rel.checked(student / f'fdx-{split}.npy', proof['fdx_scores_sha256'])
    report = dict(organizer_scorer_sha256=signature, members={k:selection['source'][k] for k in ('baseline', 'teacher')},
                  prior_fdx_weight=selection['prior_fdx_weight'], feature_names=selection['feature_names'],
                  early_grid=selection['early_grid'], selected_weight=selection['weight'])
    for stage, trained in [('chronological', temporal), ('oof', oof)]:
        path = work / ('temporal.parquet' if stage == 'chronological' else 'oof.parquet')
        cert = verify.verify_val(rel.checked(path, trained['score_sha256']), verify.RAW, scorer, [('control','score')], None)
        for wave, values in trained['waves'].items():
            check = cert['waves'][wave]['scores']
            np.testing.assert_allclose([check['control']['ndcg'], check['score']['ndcg']],
                                       [values['baseline'],values['refined']], rtol=0, atol=1e-10)
        report[stage] = dict(waves=trained['waves'], score_sha256=cert['sha256'])
    raw = rel.checked(work / 'test.parquet', saved['verification']['raw_prediction_sha256'])
    tree = verify.verify_submission(work / 'submission-lambdamart.parquet', direct.blend.TEMPLATE, raw,
                                    'score', saved['verification']['sha256'])
    candidate = pl.read_parquet(raw).sort(direct.KEYS)
    overlay = direct.overlay(student, run, work, candidate)
    parent_sha = rel.digest(run / 'public/submission.parquet')
    published = rel.read_json(rel.HERE / 'result-20pct/public-ods.json')['submissions']
    matched = next((row for row in published if row['local_sha256'] == parent_sha), {})
    overlay['primary_reference'] = dict(sha256=parent_sha, public_ndcg=matched.get('public_ndcg'))
    report['overlay'] = overlay
    output.mkdir(exist_ok=True, parents=True)
    for record, name in [(tree,'submission-fdx-prior-tree.parquet'),
                         (overlay['submission'],'submission-fdx-prior-ensemble.parquet')]:
        path = output / name
        pending = path.with_suffix('.partial')
        shutil.copyfile(record['file'], pending)
        rel.checked(pending, record['sha256']).replace(path)
        report[name] = dict(sha256=record['sha256'], rows=record['rows'], feeds=record['feeds'],
                            score_bits_verified=record['score_bits_verified'])
    write_json(output / 'metrics.json', report)
    print(output.resolve(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('student', 'run', 'work', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    package(**vars(parser.parse_args()))
