"""Verify the full-data FDX run, compare LambdaMART to 20%, and replay the public 80/10/10 recipe."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from avito_ranker.data.loader import plan_batches
from avito_ranker.metrics import ndcg_per_feed

from neural_prepare import write_json
from ..fdx_pilot.blend import pair
from ..fdx_pilot.train import training_indices
from ..swing.measure import offsets
from . import external_mix, public, release20 as rel, verify


REFERENCE = rel.HERE / 'external-20pct'
BASE20 = rel.CACHE / 'fdx-transfer-20pct'
STUDENT20 = rel.CACHE / 'fdx-20pct'
WEIGHTS = (80, 10, 10)
BASE_SHA = 'b764b9d1176f9dcd11344a2698316fc3d859e440941e32be6bf94535e4e2a3d5'
BLEND_SHA = 'cb5524a4066634edaf66e081913f28fb31100fb59aa034add217851688dd7da8'
EXTERNAL_SHA = {'E155':'19522cdf1fe45ed624b54dc6e3a1939434197a559fd118f6eb69e3eefed940c0',
                'E125b':'8ca1f7a9cd78df16bc2011d7a4f5baf7d640626ba72328cf785125accfac2df5'}


def training(student, replay):
    manifest = rel.read_json(student / 'settings.json')
    expected = dict(rel.STUDENT_ARGS, feeds=630242 if replay else 0,
                    width=128 if replay else 192, epochs=3 if replay else 10)
    if any(manifest['args'].get(k) != v for k,v in expected.items()):
        raise ValueError(f'Training arguments in {student} differ from the selected scale')
    reference = rel.read_json(STUDENT20 / 'settings.json')
    if manifest['native_input_columns'] != reference['native_input_columns'] or len(manifest['native_input_columns']) != 28:
        raise ValueError('The native feature set differs from the issued 20% run')
    table = pl.read_parquet(rel.FLAT/'train/feeds.parquet', columns=['fidx','M'])
    if len(table) != 3151208 or table['M'].sum() != 246745836 or not np.array_equal(table['fidx'],np.arange(len(table))):
        raise ValueError('The full competition training roster differs')
    selected = training_indices(len(table), expected['feeds'], expected['sample_seed'])
    sizes = table['M'].to_numpy()[selected]
    rows = int(sizes.sum())
    signature = hashlib.sha256(selected.astype('<i8',copy=False)).hexdigest()
    if ((len(selected),rows) != ((630242,49102951) if replay else (3151208,246745836))
            or (manifest['feeds'],manifest['candidate_rows'],manifest['feed_indices_sha256']) != (len(selected),rows,signature)):
        raise ValueError('Training manifest and reconstructed feed/row roster differ')
    steps = len(plan_batches(sizes, np.arange(len(sizes)), expected['max_candidates'], expected['max_feeds'])) * expected['epochs']
    states = {}
    for model in ('baseline','teacher','fdx'):
        path = student / f'{model}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        stats = checkpoint['stats']
        if (checkpoint['run'] != manifest or checkpoint['config']['model']['d_model'] != expected['width']
                or checkpoint['max_history'] != expected['history'] or not checkpoint['model']
                or (stats['steps'],stats['epochs']) != (steps,expected['epochs'])
                or (stats['pseudo_feeds'] > 0) != (model == 'fdx')):
            raise ValueError(f'Incomplete or mismatched {model} checkpoint')
        logits = {}
        splits = {'val':1389971, 'test':2904806}
        if model != 'fdx':
            splits['train'] = rows
        for split,n in splits.items():
            path_array = student / f'{model}-{split}.npy'
            values = np.load(path_array, mmap_mode='r',allow_pickle=False)
            if (values.dtype != np.float32 or values.shape != (n,)
                    or any(not np.isfinite(values[i:i+1_000_000]).all() for i in range(0,n,1_000_000))):
                raise ValueError(f'Incomplete or nonfinite predictions in {path_array}')
            logits[split] = rel.digest(path_array)
        states[model] = dict(checkpoint_sha256=rel.digest(path), predictions_sha256=logits, stats=stats)
    if len({s['predictions_sha256']['val'] for s in states.values()}) != 3:
        raise ValueError('The two teachers and the student must have distinct forecasts')
    return dict(arguments=manifest['args'], feeds=len(selected), candidates=rows, feed_indices_sha256=signature,
                manifest_sha256=rel.digest(student/'settings.json'), stages=states)


def compare_trees(stage, old, new, scorer):
    old_path, old_recipe, old_hash = old
    new_path, new_recipe, new_hash = new
    if stage == 'chronological':
        for field in ('fit_sha256','prior_control_sha256','gate_sha256','feature_names','rounds','shrinkage','fit_parameters'):
            if old_recipe[field] != new_recipe[field]:
                raise ValueError(f'Chronological recipes differ at {field}')
    else:
        for left,right in zip(old_recipe['folds'],new_recipe['folds'],strict=True):
            if any(left[k] != right[k] for k in ('held_sha256','train_sha256')):
                raise ValueError('OOF buyer folds differ')
    old_frame, new_frame = [verify.prediction_columns(p,['control','score']).sort(verify.KEYS) for p in (old_path,new_path)]
    if not old_frame.select(verify.KEYS).equals(new_frame.select(verify.KEYS)):
        raise ValueError('Validation candidate keys differ')
    verify.compare_bits(old_frame['control'],new_frame['control'])
    frame = old_frame.select(*verify.KEYS,pl.col('score').alias('reference_20pct')).with_columns(
        new_frame['score'].alias('candidate'))
    _, panels = verify.roster(frame,verify.RAW)
    meta = pl.read_parquet(rel.FLAT/'val/feeds.parquet',columns=['feed_id','user_id'])
    waves = {}
    for wave, unordered in panels.items():
        panel = unordered.sort(verify.KEYS)
        starts, sizes = offsets(panel['feed_id'].to_numpy())
        users = panel[starts].select('feed_id').join(meta,on='feed_id',validate='1:1',how='left',maintain_order='left')
        ys = panel['target'].to_numpy()
        ndcg, by_feed = {}, {}
        for name,recipe in [('reference_20pct',old_recipe),('candidate',new_recipe)]:
            ndcg[name] = scorer(panel.select('feed_id','target',pl.col(name).alias('score')))['ndcg']
            by_feed[name] = ndcg_per_feed(panel[name].to_numpy(),ys,starts,sizes)
            np.testing.assert_allclose(ndcg[name],by_feed[name].mean(),atol=1e-10,rtol=0)
            if recorded := verify.report_wave(recipe,wave):
                key = 'fdx_logits' if stage == 'chronological' else 'selected'
                np.testing.assert_allclose(ndcg[name],recorded['ndcg'][key],atol=1e-10,rtol=0)
        if users['user_id'].null_count():
            raise ValueError('Missing buyer IDs for validation comparison')
        waves[wave] = dict(feeds=len(users),rows=len(panel),ndcg=ndcg,
                           paired=pair(by_feed['candidate'],by_feed['reference_20pct'],
                                       users['user_id'].to_numpy(), users['feed_id'].to_numpy()))
    return dict(waves=waves, reference_recipe_sha256=old_hash, candidate_recipe_sha256=new_hash,
                reference_val_sha256=old_recipe['val_sha256'], candidate_val_sha256=new_recipe['val_sha256'])


def package(args):
    replay = args.replay_20pct
    student = args.student or (STUDENT20 if replay else rel.CACHE/'fdx-pilot-all')
    run = args.run or (BASE20 if replay else rel.CACHE/'fdx-transfer-all')
    if replay and args.out is None:
        raise ValueError('Use --out with a separate directory for the 20% replay')
    output = args.out or rel.HERE/'result-full'
    if output.resolve() in {(rel.HERE/p).resolve() for p in ('external-20pct','result-20pct','result','refined-20pct')}:
        raise ValueError('Choose a directory separate from the archived releases')
    if replay and output.resolve() == (rel.HERE/'result-full').resolve():
        raise ValueError('A 20% replay requires its own output directory')
    issued = rel.read_json(REFERENCE/'public-ods.json')
    mix20 = rel.read_json(REFERENCE/'comparison.json')
    expected_weights = dict(zip(('leader','E155','E125b'),WEIGHTS,strict=True))
    if (issued['status']!='Success' or issued['local_sha256'] != BLEND_SHA or issued['comparison_local_sha256'] != BASE_SHA
            or issued['weights_percent'] != expected_weights or mix20['weights_percent'] != expected_weights
            or mix20['submission_sha256'] != BLEND_SHA):
        raise ValueError('The selected 80/10/10 reference differs from the scored run')
    parents = []
    for name,override in [('E155',args.e155),('E125b',args.e125b)]:
        info = mix20['parents'][name]
        if info['sha256'] != EXTERNAL_SHA[name]:
            raise ValueError(f'Archived {name} has a different hash')
        parents.append(rel.checked(override or Path(info['file']),EXTERNAL_SHA[name]))
    data = training(student,replay)
    prior = rel.read_json(rel.HERE/'result-20pct/metrics.json')
    scorer, signature = verify.validation.organizer_scorer(verify.OFFICIAL_ZIP)
    if signature != prior['organizer_scorer_sha256']:
        raise ValueError('The official evaluation code differs')
    stages = {}
    for label,read in [('chronological',rel.temporal),('oof',rel.oof)]:
        old, new = read(STUDENT20,BASE20), read(student,run)
        if old[1]['val_sha256'] != prior['comparisons'][label]['scaled_val_sha256']:
            raise ValueError('The baseline validation scores differ from the 20% release')
        stages[label] = compare_trees(label,old,new,scorer)
    tree = verify.verify_submission(run/'tree/submission-tree.parquet',public.TEMPLATE,run/'tree/tree-test-raw.parquet',
                                    'score',rel.read_json(run/'tree/tree-oof.json')['submission_sha256'])
    base, note = rel.public(student,run)
    if (note['stages'] != public.STAGES or note['replacement']['sha256'] != tree['sha256']
            or public.keyed_score_sha256(pl.read_parquet(base).sort(verify.KEYS)) != note['final_raw_keyed_score_sha256']):
        raise ValueError('The two-stage base ensemble differs from its fixed recipe or predictions')
    reference_base = rel.checked(rel.HERE/'result-20pct/submission.parquet',BASE_SHA)
    scored = rel.checked(REFERENCE/issued['filename'],BLEND_SHA)
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        reproduction = external_mix.run(*parents, work/'reference', WEIGHTS, leader_path=reference_base)
        reproduced = work/'reference'/reproduction['submission']
        expected, observed = pl.read_parquet(scored), pl.read_parquet(reproduced)
        if not expected.select(verify.KEYS).equals(observed.select(verify.KEYS)):
            raise ValueError('The 20% replay changed the ODS sample ordering')
        verify.compare_bits(expected['score'], observed['score'])
        if replay:
            rel.checked(base,BASE_SHA)
        candidate = external_mix.run(*parents, work/'candidate', WEIGHTS, leader_path=base)
        file = work/'candidate'/candidate['submission']
        if replay:
            verify.compare_bits(observed['score'],pl.read_parquet(file, columns=['score'])['score'])
        template_keys = pl.read_parquet(public.TEMPLATE,columns=verify.KEYS).sort(verify.KEYS)
        ref_scores, new_scores = [public.read_score(path,template_keys)['score'].to_numpy()
                                  for path in (scored,file)]
        if not (candidate['saved_order_and_scores_verified'] and candidate['independent_rank_replay']
                and candidate['parents']['leader']['sha256'] == note['submission_sha256']):
            raise ValueError('The public overlay did not use the verified base')
        name = 'replay-20pct.parquet' if replay else 'submission.parquet'
        metrics = dict(mode='replay_20pct' if replay else 'full', training=data, tree_validation=stages,
                       organizer_scorer_sha256=signature, tree_submission_sha256=tree['sha256'],
                       base_sha256=note['submission_sha256'], base_receipt_sha256=rel.digest(run/'public/receipt.json'),
                       public_reference={'sha256':BLEND_SHA,'public_ndcg':issued['public_ndcg'],
                                         'replayed_sha256':reproduction['submission_sha256'],
                                         'all_score_bits_and_keys_match':True},
                       weights_percent=expected_weights, external_sha256=EXTERNAL_SHA, submission=name,
                       submission_sha256=candidate['submission_sha256'], rows=candidate['rows'],feeds=candidate['feeds'],
                       template_sha256=candidate['template_sha256'], score_bits_and_rank_replay_verified=True,
                       changes_vs_20pct_public=public.Replay(template_keys).changes(ref_scores,new_scores),
                       candidate_public_ndcg=None, candidate_ensemble_validation_ndcg=None,
                       validation_scope='Tree comparisons only. E155, E125b and SWA512 lack matching candidate validation scores.')
        staged = work/'publish'
        staged.mkdir()
        file.replace(staged/name)
        rel.checked(staged/name,candidate['submission_sha256'])
        write_json(staged/'metrics.json',metrics)
        if output.exists():
            for entry in (name,'metrics.json'):
                (staged/entry).replace(output/entry)
        else:
            staged.replace(output)
    print(output/name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('student','run','out','e155','e125b'):
        parser.add_argument('--'+flag,type=Path)
    parser.add_argument('--replay-20pct',action='store_true',help='Use 20% run and require the scored 20% base.')
    package(parser.parse_args())
