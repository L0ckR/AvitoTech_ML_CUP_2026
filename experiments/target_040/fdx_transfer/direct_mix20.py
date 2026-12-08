"""Select a direct temporal FDX + tree mix, then optionally cross-fit its adapter."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from neural_prepare import write_json
from ..fdx_pilot import blend
from ..full_graph.folds import fingerprint, save_frame
from ..swing.measure import offsets
from ..warm_adaptation.run import within_feed
from . import public, release20 as rel, verify


WEIGHTS = (0., .125, .25, .5)
KEYS = verify.KEYS
TRAJECTORY = rel.CACHE / 'trajectory/causal-65536/encoder192/step-6336'
FOLD_FILE = rel.CACHE / 'graph192-601/folds-512-expanded/oof.parquet'


def native_keys(split):
    return blend.load_split(blend.FLAT, split, rel.read_json(blend.ALIGNMENT)[split])[2]


def align(tree, keys, raw):
    frame = verify.prediction_columns(tree, ['score']).rename({'score': 'tree'}).sort(KEYS)
    fdx = pl.DataFrame(keys, schema=KEYS, orient='row').with_columns(pl.Series('fdx', raw))
    aligned = frame.join(fdx, on=KEYS, validate='1:1', how='left', maintain_order='left')
    if aligned['fdx'].null_count() or not aligned['fdx'].is_finite().all():
        raise ValueError('Missing or non-finite FDX forecast')
    return aligned


def mix(frame, weight):
    tree = frame['tree'].to_numpy()
    if weight == 0:
        return tree
    starts, _ = offsets(frame['feed_id'].to_numpy())
    bounds = np.r_[starts, len(frame)]
    return (1 - weight) * within_feed(tree, bounds) + weight * within_feed(frame['fdx'].to_numpy(), bounds)


def feed_scores(panel, weight):
    starts, sizes = offsets(panel['feed_id'].to_numpy())
    return ndcg_per_feed(mix(panel, weight), panel['target'].to_numpy(), starts, sizes)


def evaluate_waves(panels, weight, tree_report, reference):
    official, _ = verify.validation.organizer_scorer(verify.OFFICIAL_ZIP)
    meta = pl.read_parquet(blend.FLAT / 'val/feeds.parquet', columns=['feed_id', 'user_id'])
    scores = {}
    for name, unordered in panels.items():
        panel = unordered.sort(KEYS)
        starts, _ = offsets(panel['feed_id'].to_numpy())
        ids = panel[starts].select('feed_id').join(meta, on='feed_id', how='left', validate='1:1', maintain_order='left')
        if ids['user_id'].null_count():
            raise ValueError('Missing buyer for paired comparison')
        base, selected = feed_scores(panel, 0), feed_scores(panel, weight)
        baseline = verify.report_wave(tree_report, name)
        if baseline:
            np.testing.assert_allclose(base.mean(), baseline['ndcg'][reference], rtol=0, atol=1e-10)
        official_panel = panel.select('feed_id', 'target').with_columns(pl.Series('score', mix(panel, weight)))
        np.testing.assert_allclose(selected.mean(), official(official_panel)['ndcg'], rtol=0, atol=1e-10)
        scores[name] = dict(tree_ndcg=float(base.mean()), mixed_ndcg=float(selected.mean()), feeds=len(starts),
                            **blend.pair(selected, base, ids['user_id'].to_numpy(), ids['feed_id'].to_numpy()))
    return scores


def select(student, run, output):
    note = rel.adapted(student)
    tree, tree_report, tree_sha = rel.temporal(student, run)
    keys = native_keys('val')
    raw, raw_sha = blend.load_scores(student, rel.ADAPTED, 'val', len(keys), note['val_sha256'])
    frame = align(tree, keys, raw)
    scope, panels = verify.roster(frame, verify.RAW)
    if scope != 'held':
        raise ValueError('Chronological selection requires later validation only')
    early = panels['early'].sort(KEYS)
    # max() keeps the lower weight in an exact tie. The late wave enters only after selection.
    grid = {w: float(feed_scores(early, w).mean()) for w in WEIGHTS}
    weight = max(grid, key=grid.get)
    waves = evaluate_waves(panels, weight, tree_report, 'fdx_logits')
    report = dict(early_grid=grid, early_selected_weight=weight, waves=waves,
                  proceed_to_oof=weight > 0 and waves['late']['delta_ndcg'] > 0,
                  temporal_tree_receipt_sha256=tree_sha, temporal_fdx_sha256=raw_sha,
                  checkpoint_sha256=note['checkpoint_sha256'])
    write_json(output / 'selection.json', report)
    print(f'Early grid {grid}, selected {weight}, late delta {waves["late"]["delta_ndcg"]:+.8f}', flush=True)
    return report


def fold_rosters(val, test, tree_report):
    frozen = pl.read_parquet(FOLD_FILE, columns=['feed_id', 'fold']).unique()
    native = val.select('feed_id', 'user_id').join(frozen, on='feed_id', how='left', validate='1:1', maintain_order='left')
    if len(native) != len(frozen) or native['fold'].null_count() or set(native['fold']) != set(range(5)):
        raise ValueError('Frozen buyer folds must cover the native validation roster exactly')
    ids, users, labels = (native[key].to_numpy() for key in ('feed_id', 'user_id', 'fold'))
    test_users = test['user_id'].to_numpy()
    banned = np.isin(users, test_users[test_users > 0])
    for k, expected in enumerate(tree_report['folds']):
        fit, held = np.flatnonzero((labels != k) & ~banned), np.flatnonzero(labels == k)
        info = dict(train_sha256=fingerprint(ids[fit]), held_sha256=fingerprint(ids[held]),
                    train_feeds=len(fit), held_feeds=len(held))
        if (any(info[key] != expected[key] for key in info)
                or np.intersect1d(users[fit][users[fit] > 0], users[held]).size):
            raise ValueError(f'Native adapter fold {k} differs from the verified tree split')
        yield k, fit, held, info


def crossfit(student, output, temporal, tree_report):
    import torch
    from ..fdx_pilot import adapt

    torch.set_num_threads(2)
    adapt.set_threads(2)
    recipe = replace(adapt.upstream.load_finetune_recipe(), epochs=2, seeds=1, warmup_steps=15)
    if asdict(recipe) != temporal['recipe'] or list(adapt.FINETUNE_EXTRAS) != temporal['extras'] or len(temporal['extras']) != 42:
        raise ValueError('The adapter must match the chronological recipe and its 42 features')
    raw = torch.load(student / 'fdx.pt', map_location='cpu', weights_only=True)
    checkpoint = adapt.Checkpoint(adapt.RankerConfig.from_dict(raw['config']), raw['model'])
    if raw.get('max_history', adapt.MAX_HISTORY) != temporal['max_history']:
        raise ValueError('Different history budget from the chronological recipe')
    val, test = (adapt.load_split(s, checkpoint.config.view, 'cuda', temporal['max_history']) for s in ('val', 'test'))
    tables = [adapt.read_feeds(s) for s in ('val', 'test')]
    for table, data, s in zip(tables, (val, test), ('val', 'test'), strict=True):
        if not table.equals(pl.read_parquet(blend.FLAT / s / 'feeds.parquet')):
            raise ValueError('Different native and verified flat feed order')
        if not np.array_equal(data.feed_sizes, table['M'].to_numpy()):
            raise ValueError('Different candidate counts in native and verified flat feeds')
    val_scores = np.full(val.n_candidates, np.nan, dtype=np.float32)
    test_sum = np.zeros(test.n_candidates, dtype=np.float64)
    test_bounds = np.r_[test.candidate_offsets, test.n_candidates]
    artifacts = []
    for k, fit, held, info in fold_rosters(*tables, tree_report):
        rows = adapt.rows_of_feeds(val.candidate_offsets[held], val.feed_sizes[held])
        # Fixed seed 951 in every fold: same initialization and sampler policy as the temporal run.
        identity = dict(fold=k, seed=adapt.SEED, **info, recipe=asdict(recipe),
                        temporal_receipt_sha256=rel.digest(student / f'{rel.ADAPTED}.json'),
                        checkpoint_sha256=temporal['checkpoint_sha256'], code_sha256=rel.digest(Path(__file__)),
                        adapter_code_sha256=rel.digest(Path(adapt.__file__)))
        fold_file, receipt = output / f'fold-{k}.npz', output / f'fold-{k}.json'
        if receipt.exists():
            saved = rel.read_json(receipt)
            if saved['identity'] != identity:
                raise ValueError(f'Fold {k} was cached with different inputs or recipe')
            rel.checked(fold_file, saved['scores_sha256'])
        else:
            scaling, encoder = adapt.attach_temporal_extras(val, test, fit, TRAJECTORY)
            if encoder != temporal['trajectory_encoder'] or len(scaling['mean']) != 42:
                raise ValueError('Fold feature encoder differs from the temporal run')
            with adapt.tf32_matmul(True):
                model = adapt.upstream.train_fold_model(checkpoint, val, fit, adapt.SEED, recipe)
                held_raw = adapt.predict(model, val, **temporal['scoring'])[rows]
                test_raw = adapt.predict(model, test, **temporal['scoring'])
                del model
            if not np.isfinite(held_raw).all() or not np.isfinite(test_raw).all():
                raise ValueError(f'Non-finite fold {k} prediction')
            pending = fold_file.with_suffix('.partial.npz')
            np.savez(pending, val=held_raw, test=test_raw)
            pending.replace(fold_file)
            saved = dict(identity=identity, scaling=scaling, scores_sha256=rel.digest(fold_file))
            write_json(receipt, saved)
        with np.load(fold_file, allow_pickle=False) as scores:
            if scores['val'].shape != rows.shape or scores['test'].shape != test_sum.shape or np.isfinite(val_scores[rows]).any():
                raise ValueError(f'Overlapping or misaligned fold {k}')
            val_scores[rows] = scores['val']
            test_sum += within_feed(scores['test'], test_bounds)
        artifacts.append(dict(fold=k, receipt_sha256=rel.digest(receipt), **info))
        print(f'Completed direct FDX fold {k}, held {len(held)} feeds', flush=True)
    if not np.isfinite(val_scores).all() or not np.isfinite(test_sum).all():
        raise ValueError('Incomplete cross-fitted predictions')
    return val_scores, (test_sum / len(artifacts)).astype('f4'), artifacts


def write_candidate(frame, output, prefix):
    raw = output / f'{prefix}-raw.parquet'
    save_frame(frame, raw)
    path = output / f'{prefix}.parquet'
    record = blend.serialize_submission(path, frame['score'].to_numpy(), frame.select(KEYS).to_numpy(), blend.TEMPLATE)
    return verify.verify_submission(path, blend.TEMPLATE, raw, 'score', record['sha256'])


def overlay(student, run, output, candidate):
    primary, receipt = rel.public(student, run)
    keys = candidate.select(KEYS)
    integer = public.Replay(keys)
    records = receipt['historical_sources']

    def read(name):
        source = records[name]
        return public.read_score(rel.checked(Path(source['file']), source['sha256']), keys)

    swa, neural = read('swa512'), read('neural')
    old_stage1 = public.blend_stage(swa, read('lambdamart'), integer, 3)
    public.exact_score(old_stage1['score'], read('swa_and_tree')['score'])
    champion = read('champion')
    public.exact_score(public.blend_stage(neural, old_stage1, integer, 1)['score'], champion['score'])
    stage1 = public.blend_stage(swa, candidate, integer, 3)
    result = public.blend_stage(neural, stage1, integer, 1)
    output_proof = write_candidate(result, output, 'submission-overlay')
    return dict(submission=output_proof, stages=public.STAGES, public_ndcg=None, validation_ndcg=None,
                historical_champion=records['champion'], historical_replay_matched=True,
                changes_vs_primary=integer.changes(public.read_score(primary, keys)['score'].to_numpy(), result['score'].to_numpy()),
                changes_vs_champion=integer.changes(champion['score'].to_numpy(), result['score'].to_numpy()))


def oof(student, run, output):
    decision = select(student, run, output)
    if not decision['proceed_to_oof']:
        print('The chronological checks did not select the FDX addition.', flush=True)
        return
    val_tree, tree_report, tree_sha = rel.oof(student, run)
    val_keys, test_keys = native_keys('val'), native_keys('test')
    val_scores, test_scores, artifacts = crossfit(student, output, rel.adapted(student), tree_report)
    frame = align(val_tree, val_keys, val_scores)
    scope, panels = verify.roster(frame, verify.RAW)
    if scope != 'all':
        raise ValueError('Expected all OOF feeds')
    weight = decision['early_selected_weight']
    waves = evaluate_waves(panels, weight, tree_report, 'selected')
    frame = frame.with_columns(pl.Series('score', mix(frame, weight)))
    saved = output / 'oof.parquet'
    save_frame(frame, saved)
    proof = dict(weight=weight, fold_seed=951, folds=artifacts, waves=waves, oof_sha256=rel.digest(saved),
                 selection_sha256=rel.digest(output / 'selection.json'), tree_receipt_sha256=tree_sha,
                 aggregate='Within-feed z score per test fold; average across five folds; z score for mixing.',
                 promoted=waves['all']['delta_ndcg'] > 0)
    if proof['promoted']:
        test = align(run / 'tree/tree-test-raw.parquet', test_keys, test_scores)
        candidate = test.select(KEYS).with_columns(pl.Series('score', mix(test, weight)))
        proof['test'] = write_candidate(candidate, output, 'submission-mixed-tree')
        proof['overlay'] = overlay(student, run, output, candidate)
    write_json(output / 'oof.json', proof)
    print(f'OOF delta {waves["all"]["delta_ndcg"]:+.8f}, promoted {proof["promoted"]}', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['select', 'oof'])
    parser.add_argument('--student', type=Path, default=rel.CACHE / 'fdx-20pct')
    parser.add_argument('--run', type=Path, default=rel.CACHE / 'fdx-transfer-20pct')
    args = parser.parse_args()
    output = args.run / 'direct-mix'
    output.mkdir(exist_ok=True, parents=True)
    if args.stage == 'select':
        select(args.student, args.run, output)
    else:
        oof(args.student, args.run, output)


if __name__ == '__main__':
    main()
