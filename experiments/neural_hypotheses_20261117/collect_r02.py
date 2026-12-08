"""Verify and archive the completed H1/H2 Kaggle outputs. Local I/O only."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

# Small matrix products in the clustered sign-flip test use a single BLAS thread.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('POLARS_MAX_THREADS', '2')
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/neural_fulltrain_20261117'))
from compare import checked_scores, digest, independent_ensemble, per_feed_ndcg, verify_official_labels

KEYS = ['feed_id', 'item_id']
STATUS = HERE / 'collection-r02.json'


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_status(state, **details):
    value = {'state': state, 'pid': os.getpid(), 'updated_at': datetime.now(timezone.utc).isoformat(), **details}
    temp = STATUS.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(STATUS)


def close_enough(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def check_provenance(args, h1, h2):
    plan = read(HERE / 'plan.json')
    execution = read(HERE / 'execution.json')
    require(execution['stages'][-1]['script_sha256'] == plan['package_sha256'], 'Unexpected Kaggle package')
    main_hash = digest(args.main / 'campaign.json')
    for name, report in [('h1', h1), ('h2', h2)]:
        require(report['state'] == 'completed' and report['main_campaign_sha256'] == main_hash, name + ' main dependency mismatch')
        require(report['protocol_sha256'] == plan['protocols'][name]['sha256'] == digest(HERE / name / 'protocol.json'), name + ' protocol mismatch')
    folds = pl.read_parquet(args.artifacts / 'h1/folds.parquet')
    require(len(folds) == folds['feed_id'].n_unique() == 7543, 'OOF feed count mismatch')
    require(folds.group_by('user_group').agg(pl.col('fold').n_unique())['fold'].max() == 1, 'Users overlap across folds')
    observed = {(entry['seed'], entry['fold']) for entry in h1['oof']}
    require(len(h1['oof']) == 9 and observed == {(s, f) for s in (666, 42, 2026) for f in range(3)}, 'Unexpected OOF folds')
    for row in h1['oof']:
        folder = args.main / f"seed-{row['seed']}"
        held = len(folds.filter(pl.col('fold') == row['fold']))
        require(row['production_checkpoint_sha256'] == digest(folder / 'pretrained.pt') and row['epochs'] == read(folder / 'run.json')['selected_epoch'], 'OOF initialization or epoch mismatch')
        require(row['held_feeds'] == held and row['train_feeds'] == 7543 - held, 'OOF split differs from fold table')
    require(h2['seeds'] == [666, 42] and h2['initial_checkpoint_sha256'] == digest(args.main / 'seed-666/pretrained.pt'), 'H2 initialization mismatch')
    recovery = h2['recovery']
    require(len(recovery['parts']) == recovery['expected_parts'] == 512 and recovery['train_max_timestamp'] < recovery['target_min_timestamp'], 'H2 recovery source coverage or timing differs')
    require(recovery['lookup_sha256'] == digest(args.artifacts / 'h2/recovery_lookup.npz'), 'Recovery lookup hash mismatch')
    for arms in h2['runs'].values():
        a, b = arms['control'], arms['status_recovery']
        for key in ('initial_training_rng_sha256', 'total_optimizer_steps'):
            require(a[key] == b[key], 'H2 paired budgets or RNG differ')
        for arm in (a, b):
            history = arm['history']
            require([row['epoch'] for row in history] == list(range(21)), 'Unexpected H2 epochs')
            require(arm['selected_epoch'] == max(history, key=lambda row: row['tuning']['ndcg'])['epoch'], 'H2 epoch selection differs')
        for x, y in zip(a['history'][1:], b['history'][1:]):
            require(all(x[key] == y[key] for key in ('feed_order_sha256', 'rng_before_epoch_sha256', 'steps', 'learning_rate')), 'H2 pair differs at epoch ' + str(x['epoch']))


def check_metrics(args, h1, h2):
    source, main = args.artifacts, args.main
    anchor = checked_scores(main / 'ensemble-validation.parquet', labels=True)
    verify_official_labels(anchor, args.raw_val)
    meta = (pl.scan_parquet(str(args.raw_val / 'impressions/*.parquet'))
            .filter(pl.col('timestamp') > 1790110848)
            .select(pl.col('feed_id').cast(pl.Int64), (pl.col('timestamp') <= 1790233728).alias('tuning'),
                    pl.when(pl.col('user_id') > 0).then(pl.col('user_id').cast(pl.Int64)).otherwise(-pl.col('feed_id').cast(pl.Int64)-1).alias('user_cluster'))
            .sort('feed_id').collect())
    require(len(meta) == 6880 and meta['tuning'].sum() == 2069, 'Unexpected chronological validation splits')
    comparisons = {'h1': [('baseline_ndcg', 'main'), ('candidate_ndcg', 'h1')],
                   'h2': [('control_ndcg', 'control'), ('h2_ndcg', 'status_recovery'), ('main_ndcg', 'main')]}
    files = {'h1': 'h1/validation_predictions.parquet', 'control': 'h2/control-validation.parquet', 'status_recovery': 'h2/status_recovery-validation.parquet'}
    values = {}
    for study, methods in comparisons.items():
        table = pl.read_parquet(source / study / 'per_feed.parquet').sort('feed_id')
        require(table.select(meta.columns).cast(meta.schema).equals(meta), 'Per-feed metadata differs from raw val')
        for column, method in methods:
            frame = anchor if method == 'main' else checked_scores(source / files[method], anchor, labels=True)
            if method == 'h1':
                np.testing.assert_array_equal(frame['baseline'].to_numpy(), anchor['score'].to_numpy())
            ids, ndcg = per_feed_ndcg(*(frame[c].to_numpy() for c in ('feed_id', 'target', 'score')))
            np.testing.assert_array_equal(ids, meta['feed_id'].to_numpy())
            close_enough(ndcg, table[column].to_numpy())
            values[method] = {}
            for split, flag in [('tuning', True), ('late', False)]:
                mean = float(ndcg[meta['tuning'].to_numpy() == flag].mean())
                values[method][split] = mean
                if study == 'h1':
                    close_enough(mean, h1['candidate'][split][column])
                else:
                    close_enough(mean, h2['metrics'][split][column.removesuffix('_ndcg')])
    require(h1['selected_h1'] == (h1['candidate']['tuning']['delta'] > 0), 'H1 tune-only selection mismatch')
    return values


def check_submissions(args, h1):
    template = pl.read_parquet(args.template, columns=KEYS).cast({name: pl.Int64 for name in KEYS}).sort(KEYS)
    require(len(template) == 2904806 and template['feed_id'].n_unique() == 28595, 'Official template coverage differs')
    def checked(path):
        require(dict(pl.read_parquet_schema(path)) == {'feed_id': pl.Int32, 'item_id': pl.Int32, 'score': pl.Float32}, 'Invalid submission schema: ' + str(path))
        return checked_scores(path, template)
    sources = {'h1-candidate': args.artifacts / 'h1/submission-h1-candidate.parquet', 'h1-selected': args.artifacts / 'h1/submission.parquet',
               **{arm: args.artifacts / f'h2/submission-{arm}.parquet' for arm in ('control', 'status_recovery')}}
    expected = sources['h1-candidate'] if h1['selected_h1'] else args.main / 'submission-ensemble.parquet'
    # Check the published candidate too when tune selects the baseline instead.
    checked(sources['h1-candidate'])
    np.testing.assert_array_equal(checked(expected)['score'].to_numpy(), checked(sources['h1-selected'])['score'].to_numpy())
    for arm in ('control', 'status_recovery'):
        predictions = [checked(args.artifacts / f'h2/{arm}-seed-{seed}/submission.parquet') for seed in [666, 42]]
        np.testing.assert_array_equal(independent_ensemble(predictions), checked(sources[arm])['score'].to_numpy())
    return sources


def collect(args):
    h1, h2 = [read(args.artifacts / arm / 'run.json') for arm in ('h1', 'h2')]
    check_provenance(args, h1, h2)
    metrics = check_metrics(args, h1, h2)
    paths = check_submissions(args, h1)
    kaggle = read(args.artifacts / 'comparison/results.json')
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(HERE / 'joint_analysis.py'), '--h1', str(args.artifacts / 'h1/per_feed.parquet'),
                        '--h2', str(args.artifacts / 'h2/per_feed.parquet'), '--output', tmp], check=True)
        local = read(Path(tmp) / 'results.json')
    require(kaggle['source_sha256'] == local['source_sha256'] and kaggle['decisions'] == local['decisions'], 'Joint source or Holm decisions differ')
    require(len(kaggle['statistics']) == len(local['statistics']) == 4, 'Joint comparison incomplete')
    for observed, recomputed in zip(kaggle['statistics'], local['statistics']):
        for key, value in recomputed.items():
            if isinstance(value, str):
                require(observed[key] == value, 'Statistics label mismatch')
            else:
                close_enough(observed[key], value)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    hashes = {name: digest(path) for name, path in paths.items()}
    report = {'state': 'completed', 'metrics': metrics, 'paired_statistics': local['statistics'], 'decisions': local['decisions'],
              'h1_tune_selection': 'candidate' if h1['selected_h1'] else 'main', 'h2_paired_seed_deltas': h2['paired_seed_deltas'],
              'recovered_events_by_split': h2['runs']['666']['status_recovery']['coverage'], 'h2_mapped_item_ids': h2['recovery']['mapped_ids'],
              'test_rows': 2904806, 'test_feeds': 28595, 'files_sha256': hashes, 'new_public_score': None, 'limitations': local['limitations']}
    if args.output.exists():
        require(read(args.output / 'report.json') == report, 'Existing archive report differs')
        require(all(digest(args.output / f'{name}.parquet') == value for name,value in hashes.items()), 'Existing archived submission differs')
    else:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp) / 'checked'; dest.mkdir()
            for name,path in paths.items():
                shutil.copy2(path, dest / f'{name}.parquet')
            (dest / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            dest.rename(args.output)
    save_status('completed', output=str(args.output), metrics=metrics, decisions=local['decisions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--artifacts', type=Path, default=Path('/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02'))
    parser.add_argument('--main', type=Path, default=Path('/tmp/avito-fulltrain/results/train-r02'))
    parser.add_argument('--raw-val', type=Path, default=Path('/tmp/avito-model-plan/real_val'))
    parser.add_argument('--template', type=Path, default=Path('/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet'))
    parser.add_argument('--output', type=Path, default=ROOT / 'solution/neural-hypotheses-r02')
    args = parser.parse_args()
    with (HERE / '.collection-r02.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Collector already running', flush=True)
            return
        while True:
            execution = read(HERE / 'execution.json')
            if execution['state'] == 'completed':
                break
            if execution['state'] == 'failed':
                raise RuntimeError('Kaggle campaign failed: ' + execution.get('error', 'see execution.json'))
            if not args.wait:
                print('Waiting for completed hypothesis artifacts', flush=True)
                return
            save_status('waiting', campaign_state=execution['state'])
            time.sleep(45)
        save_status('verifying')
        collect(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_status('failed', error=repr(error))
        raise
