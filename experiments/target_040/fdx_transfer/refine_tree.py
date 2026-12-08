"""Fit LambdaMART around a prior that includes the FDX student and expose teacher agreement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data import flatten

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..full_graph import folds, pool, segments
from ..promotion import composition
from ..swing.measure import ndcg
from ..warm_adaptation.run import within_feed
from . import tree, verify


def read(path):
    return json.loads(path.read_text())


def design(args, split):
    frame, experts, adapted, bounds, base, weights, _, identity = tree.load_inputs(args, split)
    matrix, names, _, provenance = tree.extra_features(args, split, frame, base, identity['features'])
    del base
    feeds = flatten.read_feeds(split)
    keys = pl.DataFrame({'feed_id': np.repeat(feeds['feed_id'].to_numpy(), feeds['M'].to_numpy()),
                         'item_id': flatten.read_flat(split, 'cand_item_id')})
    teachers = []
    for model in ('baseline', 'teacher'):
        path = args.pilot / f'{model}-{split}.npy'
        data = np.load(path, mmap_mode='r')
        if data.shape != (len(keys),) or not np.isfinite(data).all():
            raise ValueError(f'Invalid {model} source scores')
        provenance[model] = pool.digest(path)
        keys = keys.with_columns(pl.Series(model, data))
    aligned = tree.exact_features(frame.select(pool.KEYS), keys)
    for model in aligned.columns:
        teachers.append(within_feed(aligned[model].to_numpy(), bounds))
    student = matrix[:, names.index('fdx_train_only_z')]
    names = [*names, 'teacher_mean_z', 'teacher_absolute_difference_z']
    matrix = np.column_stack((matrix, .5 * (teachers[0] + teachers[1]), np.abs(teachers[0] - teachers[1])))
    return frame, experts, adapted, bounds, matrix, names, student, weights, identity, provenance


def start_score(experts, weights, student):
    return (.5 * (experts @ weights) + .5 * student).astype('f4')


def parent_scores(table, path, expected_hash):
    if pool.digest(path) != expected_hash:
        raise ValueError('Parent predictions differ from their report')
    return pool.join_exact(table.select(pool.KEYS), path, 'score', 'old')['old'].to_numpy()


def combine(old, new, weight):
    return ((1 - weight) * old + weight * new).astype('f4')


def original_parent(parent, stage):
    if stage == 'temporal':
        report = read(parent / 'tree-temporal.json')
        return dict(path=parent / 'tree-temporal-val.parquet', sha256=report['val_sha256'],
                    train_sha256=report['fit_sha256'],
                    scores={k: report['waves']['both' if k == 'held' else k]['ndcg']['fdx_logits']
                            for k in ('early', 'late', 'held')})
    report = read(parent / 'tree-oof.json')
    if stage == 'test':
        return dict(path=parent / 'tree-test-raw.parquet', sha256=report['raw_test_sha256'])
    return dict(path=parent / 'tree-oof-val.parquet', sha256=report['val_sha256'], folds=report['folds'],
                scores={k: w['ndcg']['selected'] for k, w in report['waves'].items()})


def run(args, feature_design=design, reference=original_parent):
    frame, experts, adapted, bounds, x, names, student, weights, identity, source = feature_design(args, 'val')
    start, sizes = bounds[:-1], np.diff(bounds)
    ids, users, time = (frame[key].to_numpy()[start] for key in ('feed_id','user_id','timestamp'))
    all_ids, targets = frame['feed_id'].to_numpy(), frame['target'].to_numpy()
    strata = segments.segments('val')
    np.testing.assert_array_equal(strata['feed_id'].to_numpy(), ids)
    cells, counts = composition.strata(strata), np.asarray(identity['target_mix']['test_counts'])
    test_users = flatten.read_feeds('test')['user_id'].to_numpy()
    current_temporal = reference(args.parent, 'temporal')
    gate = read(tree.GATE)
    held = time > validation.FIT_END
    exclude = np.union1d(users[held], test_users)
    fit = ~held & ~np.isin(users, exclude[exclude > 0])
    sha = hashlib.sha256(np.sort(ids[fit]).astype('<i4').tobytes()).hexdigest()
    if sha != current_temporal['train_sha256'] or sha != gate['train_sha'] or fit.sum() != 7492:
        raise ValueError('Chronological buyers differ from release')
    mass, _ = tree.parent.importance(cells, counts, sizes, fit, 61019)
    rows = np.repeat(held, sizes)
    held_frame = frame.filter(pl.Series(rows))
    old = parent_scores(held_frame, current_temporal['path'], current_temporal['sha256'])
    held_bounds = np.r_[0,np.cumsum(sizes[held])]
    companion = gate['companion']
    peers = [(args.temporal_adapter, gate['temporal_held_sha'], gate['temporal_adapter_sha']),
             (Path(companion['root']), companion['held_sha'], companion['weights'])]
    held_adapter = tree.temporal_adapter(peers, held_frame.select(pool.KEYS), held_bounds, sha)
    initial = start_score(experts, np.asarray(gate['weights']), student)
    corrected, _ = tree.train_residual(args, x, names, len(names), targets, sizes, initial, fit, mass['context'], rows)
    new = .5 * (held_adapter + within_feed(corrected, held_bounds))
    early = time[held] <= validation.TUNE_END
    early_rows = np.repeat(early, sizes[held])
    choices = (0., .5, 1.)
    grid = {w: float(ndcg(all_ids[rows][early_rows], targets[rows][early_rows],
                          combine(old[early_rows], new[early_rows], w)).mean()) for w in choices}
    chosen = max(choices, key=grid.get)
    selection = {'source': source, 'training_feeds_sha256': sha, 'early_grid': grid,
                 'weight': chosen, 'prior_fdx_weight': .5, 'parent_sha256': current_temporal['sha256'],
                 'feature_names': names, 'script_sha256': pool.digest(Path(__file__))}
    write_json(args.out / 'selection.json', selection)
    print('Frozen early grid', grid, 'weight', chosen, flush=True)
    selected = combine(old, new, chosen)
    def compare(feed, labels, before, after, groups, feed_users, feed_ids):
        baseline, refined = [ndcg(feed, labels, values) for values in (before,after)]
        return {wave:dict(feeds=int(mask.sum()), baseline=float(baseline[mask].mean()), refined=float(refined[mask].mean()),
                          **pool.pair(refined[mask], baseline[mask], feed_users[mask], feed_ids[mask]))
                for wave, mask in groups}
    waves = compare(all_ids[rows], targets[rows], old, selected,
                    [('early',early),('late',~early),('held',np.ones(held.sum(),bool))],users[held],ids[held])
    for key in ('early', 'late', 'held'):
        np.testing.assert_allclose(waves[key]['baseline'], current_temporal['scores'][key], atol=1e-10,rtol=0)
    temporal_path = args.out / 'temporal.parquet'
    folds.save_frame(held_frame.select(pool.KEYS).with_columns(pl.Series('control', old), pl.Series('score', selected)),temporal_path)
    write_json(args.out / 'temporal.json', dict(selection=selection,waves=waves,score_sha256=pool.digest(temporal_path)))
    print('Chronological results', waves,flush=True)
    if chosen == 0 or waves['late']['delta'] <= 0 or waves['held']['delta'] <= 0:
        return

    current_oof = reference(args.parent, 'oof')
    fold_table = pl.read_parquet(Path(identity['sources']['adapter']['root']) / 'oof.parquet', columns=[*pool.KEYS,'fold'])
    if not fold_table.select(pool.KEYS).equals(frame.select(pool.KEYS)):
        raise ValueError('Nonmatching OOF rows')
    labels = fold_table['fold'].to_numpy()[start]
    banned = np.isin(users, test_users[test_users > 0])
    fitted = []
    branches = np.full(frame.height,np.nan,'f4')
    for k, weight in enumerate(weights):
        fit, hold = (labels != k) & ~banned, labels == k
        archived = current_oof['folds'][k]
        if (folds.fingerprint(ids[fit]) != archived['train_sha256'] or folds.fingerprint(ids[hold]) != archived['held_sha256']):
            raise ValueError('Different OOF fold')
        mass, _ = tree.parent.importance(cells,counts,sizes,fit,61019+k)
        rows = np.repeat(hold,sizes)
        initial = start_score(experts, weight, student)
        branches[rows], model = tree.train_residual(args,x,names,len(names),targets,sizes,initial,fit,mass['context'],rows)
        fitted.append(model)
        print('Finished OOF fold',k,flush=True)
    if not np.isfinite(branches).all():
        raise ValueError('Incomplete OOF forecast')
    old = parent_scores(frame, current_oof['path'], current_oof['sha256'])
    selected = combine(old, .5 * (adapted + within_feed(branches,bounds)), chosen)
    waves = compare(all_ids, targets, old, selected,
                    [('early',(time > validation.FIT_END) & (time <= validation.TUNE_END)),('late',time > validation.TUNE_END),
                     ('all',np.ones(len(time),bool))],users,ids)
    for wave, scores in waves.items():
        np.testing.assert_allclose(scores['baseline'],current_oof['scores'][wave],atol=1e-10,rtol=0)
    val_path = args.out / 'oof.parquet'
    folds.save_frame(frame.select(pool.KEYS).with_columns(pl.Series('control', old),pl.Series('score',selected)),val_path)
    oof_report = dict(waves=waves,score_sha256=pool.digest(val_path),folds=current_oof['folds'],
                      parent_sha256=current_oof['sha256'],selection_sha256=pool.digest(args.out/'selection.json'))
    write_json(args.out / 'oof.json', oof_report)
    print('OOF results', waves, flush=True)
    if waves['all']['delta'] <= 0:
        return

    del frame, x, student, experts, adapted, branches
    frame, experts, adapted, bounds, x, test_names, student, test_weights, test_id, test_source = feature_design(args, 'test')
    if test_names != names or test_id != identity:
        raise ValueError('OOF and test inputs differ')
    predictions = []
    for k,(model,weight) in enumerate(zip(fitted,test_weights,strict=True)):
        np.testing.assert_array_equal(weights[k],weight)
        value = (start_score(experts,weight,student) + tree.parent.SHRINK * model.predict(x,num_threads=args.threads)).astype('f4')
        predictions.append(within_feed(value,bounds))
    current_test = reference(args.parent, 'test')
    current = parent_scores(frame, current_test['path'], current_test['sha256'])
    new = .5 * (adapted + within_feed(np.mean(predictions,axis=0),bounds))
    selected = combine(current,new,chosen)
    raw, submission = args.out / 'test.parquet', args.out / 'submission-lambdamart.parquet'
    frame = frame.select(pool.KEYS).with_columns(pl.Series('score',selected))
    folds.save_frame(frame, raw)
    write_submission(frame,args.raw / 'sample_submission.parquet',submission)
    proof = verify.verify_submission(submission,args.raw / 'sample_submission.parquet',raw,'score',None)
    write_json(args.out / 'submission.json',dict(verification=proof,test_source=test_source,
                                                   matching_oof=pool.digest(val_path)))


def options(default_parent, default_output):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=default_output)
    parser.add_argument('--pilot',type=Path,default=tree.CACHE / 'fdx-20pct')
    parser.add_argument('--parent',type=Path,default=default_parent)
    args = parser.parse_args()
    args.raw = tree.CACHE / 'raw/competition'
    args.mixture = tree.CACHE / 'slate-mixture-544-graph-student64'
    args.temporal_adapter = tree.slate_mixture.GRAPH / 'finetune-512-expanded'
    args.trajectory = tree.CACHE / 'trajectory/causal-65536/encoder192/step-6336'
    args.logits_only, args.threads = False, 3
    args.out.mkdir(parents=True,exist_ok=True)
    return args


if __name__ == '__main__':
    run(options(tree.CACHE / 'fdx-transfer-20pct/tree', tree.CACHE / 'fdx-refine-20pct/prior-tree'))
