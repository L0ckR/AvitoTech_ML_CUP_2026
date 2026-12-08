"""Package private CPU preparation or a multi-seed GPU run for Kaggle."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path


def run_seed_jobs(seeds, devices, worker, on_state=None, terminate_timeout=5):
    """Run at most one seed per device; any failure stops every child process."""
    import os
    import signal
    import subprocess
    import threading
    import time
    from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, wait

    if not seeds or not devices:
        raise ValueError("Seeds and devices must be nonempty")
    lock, stopped = threading.RLock(), threading.Event()
    active, results, states, failure = {}, {}, {}, []

    def emit(seed, state, **details):
        with lock:
            states[seed] = state
            if on_state is not None:
                on_state(seed, state, **details)

    def signal_child(process, sig):
        try:
            if os.name == "posix":
                os.killpg(process.pid, sig)
            elif process.poll() is None:
                process.terminate() if sig == signal.SIGTERM else process.kill()
        except ProcessLookupError:
            pass

    def abort(seed, error):
        with lock:
            if failure:
                return
            failure.append((seed, error))
            stopped.set()
            processes = list(active.values())
        try:
            emit(seed, "failed", error=repr(error))
        finally:
            # Signal all groups first, then reap. Kill remaining descendants even
            # when their parent already exited, so inherited stdout cannot hang.
            for process in processes:
                signal_child(process, signal.SIGTERM)
            deadline = time.monotonic() + terminate_timeout
            for process in processes:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    signal_child(process, signal.SIGKILL)
            for process in processes:
                process.wait()

    def command(seed, device, argv, *, phase, log, env=None):
        with lock:
            if stopped.is_set():
                raise CancelledError("Another seed failed before child launch")
            process = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1,
                                       start_new_session=os.name == "posix")
            active[seed] = process
            emit(seed, phase, device=device, pid=process.pid)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[seed {seed}] {line.rstrip()}", flush=True)
            returncode = process.wait()
            if returncode:
                raise RuntimeError(f"Seed {seed} {phase} exited {returncode}; inspect its saved log")
            if stopped.is_set():
                raise CancelledError("Another seed failed")
        except BaseException as error:
            abort(seed, error)
            raise
        finally:
            process.stdout.close()
            with lock:
                active.pop(seed, None)

    def guarded(seed, device):
        try:
            if stopped.is_set():
                raise CancelledError("Cancelled before seed start")
            emit(seed, "starting", device=device)
            result = worker(seed, device, lambda argv, **kwargs: command(seed, device, argv, **kwargs))
            with lock:
                if stopped.is_set():
                    raise CancelledError("Campaign failed before seed completion")
                emit(seed, "completed", device=device)
            return result
        except BaseException as error:
            abort(seed, error)
            if failure[0][0] != seed:
                emit(seed, "cancelled", reason="peer_failed")
            raise

    remaining = iter(seeds)
    pool = ThreadPoolExecutor(max_workers=len(devices))
    pending = {}
    try:
        for seed in seeds:
            emit(seed, "pending")
        for device in devices:
            seed = next(remaining, None)
            if seed is not None:
                pending[pool.submit(guarded, seed, device)] = (seed, device)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            freed = []
            # Observe every completed future before submitting replacements.
            for future in done:
                seed, device = pending.pop(future)
                results[seed] = future.result()
                freed.append(device)
            with lock:
                if stopped.is_set():
                    raise CancelledError("A seed failed while another completed")
                for device in freed:
                    seed = next(remaining, None)
                    if seed is not None:
                        pending[pool.submit(guarded, seed, device)] = (seed, device)
    except BaseException as error:
        abort(None, error)
        for future in pending:
            future.cancel()
        for seed in seeds:
            if states.get(seed) == "pending":
                emit(seed, "cancelled", reason="never_started_after_peer_failure")
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        failed_seed, cause = failure[0]
        raise RuntimeError(f"Campaign aborted after seed {failed_seed} failed: {cause}") from cause
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return [results[seed] for seed in seeds]


def audit_training_keys(prepared, raw_train, parts, *, expected_parts=512):
    """Check all cached train candidate rows by (feed_id,item_id,pos) before GPU work."""
    import numpy as np
    import polars as pl
    from pathlib import Path

    keys = ["feed_id", "item_id", "pos"]
    names = [part["part"] for part in parts]
    if len(names) != expected_parts or len(set(names)) != expected_parts:
        raise ValueError(f"Expected {expected_parts} distinct train shard names")
    total, feeds, repeated_pairs = 0, [], 0
    for number, name in enumerate(names, 1):
        raw = pl.read_parquet(Path(raw_train) / "impressions" / name, columns=keys)
        if raw["feed_id"].null_count() or raw["feed_id"].n_unique() != len(raw):
            raise ValueError(f"Invalid raw feed identifiers in {name}")
        feeds.append(raw["feed_id"].to_numpy())
        raw = raw.explode("item_id", "pos")
        cached = pl.read_parquet(Path(prepared) / "features/train" / name, columns=keys)
        for source, frame in (("raw", raw), ("prepared", cached)):
            if not all(frame.schema[key].is_integer() for key in keys):
                raise ValueError(f"Noninteger {source} candidate key in {name}")
            if frame.null_count().to_numpy().any() or (frame["pos"] < 0).any():
                raise ValueError(f"Missing/invalid {source} candidate position in {name}")
            if frame.select(pl.struct(keys).n_unique()).item() != len(frame):
                raise ValueError(f"Ambiguous {source} (feed_id,item_id,pos) in {name}")
        if not raw.select(pl.col(keys).cast(pl.Int64)).sort(keys).equals(
                cached.select(pl.col(keys).cast(pl.Int64)).sort(keys)):
            raise ValueError(f"Prepared keys/positions do not match raw candidates in {name}")
        repeated_pairs += len(raw) - raw.select(pl.struct(keys[:2]).n_unique()).item()
        total += len(raw)
        if number % 32 == 0 or number == len(names):
            print(json.dumps({"preflight_train_parts": number, "candidates": total}), flush=True)
    identifiers = np.concatenate(feeds)
    if len(np.unique(identifiers)) != len(identifiers):
        raise ValueError("Duplicate feed identifiers across train shards")
    return {"state": "passed", "parts": len(names), "feeds": len(identifiers),
            "candidates": total, "keys": keys, "repeated_feed_item_rows_preserved": repeated_pairs}


RUNTIME = r'''
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

''' + inspect.getsource(run_seed_jobs) + '\n' + inspect.getsource(audit_training_keys) + r'''

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", POLARS_MAX_THREADS="2", OMP_NUM_THREADS="2")
working = Path('/kaggle/working')
code = Path('/tmp/avito-code')
code.mkdir(exist_ok=True)
for name, source in sources.items():
    (code / name).write_text(source)
(working / 'source-hashes.json').write_text(json.dumps({name: hashlib.sha256(source.encode()).hexdigest()
                                                     for name, source in sources.items()}, indent=2))
(code / 'feature-manifest.json').write_text(json.dumps(feature_manifest))
archive, = Path('/kaggle/input').rglob('competition.zip')
scratch = Path('/tmp/avito-neural-data')

def run(module, options, **kwargs):
    subprocess.run([sys.executable, '-u', str(code / module), *map(str, options)], check=True, **kwargs)

if stage == 'prepare':
    run('neural_prepare.py', ['--archive', archive, '--output', scratch, '--train-features'])
    paths = ['val', 'test', 'features', 'priors', 'prior-map.json', 'preparation.json', 'sample_submission.parquet']
    needed = sum(p.stat().st_size for name in paths for p in
                 ((scratch / name).rglob('*') if (scratch / name).is_dir() else [scratch / name]) if p.is_file())
    if needed + (128 << 20) > shutil.disk_usage(working).free:
        raise OSError(f'Derived data exceeds notebook output budget: {needed}')
    destination = working / 'prepared'
    destination.mkdir()
    for name in paths:
        source = scratch / name
        if source.is_dir():
            shutil.copytree(source, destination / name)
        else:
            shutil.copy2(source, destination / name)
    (destination / 'feature-manifest.json').write_text(json.dumps(feature_manifest, indent=2))
    print(json.dumps({'state':'completed', 'output_bytes': needed}), flush=True)
else:
    import numpy as np
    import polars as pl
    import torch
    sys.path.insert(0, str(code))
    from evaluate import ranking_metrics, write_submission
    prior_map, = Path('/kaggle/input').rglob('prior-map.json')
    prepared = prior_map.parent
    preparation = json.loads((prepared / 'preparation.json').read_text())
    if len(preparation['splits']['train']['parts']) != 512:
        raise ValueError('Expected all 512 prepared train shards')
    devices = list(range(min(torch.cuda.device_count(), len(seeds))))
    if not devices:
        raise RuntimeError('GPU run requires at least one CUDA device')
    report = {'state':'running','seeds':seeds,'pretraining_epochs':pretrain_epochs,
              'phase':'preflight','seed_states':{},
              'data':{key:{k:value[k] for k in ('feeds','candidates')} for key,value in preparation['splits'].items()},
              'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
              'selection':'Checkpoint by tune NDCG; equal-weight rank ensemble of all requested seeds; late reused'}
    def save_report():
        temporary = working / 'campaign.json.tmp'
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(working / 'campaign.json')

    save_report()
    try:
        run('neural_prepare.py', ['--archive', archive, '--output', scratch, '--splits', 'train',
                                  '--skip-priors', '--skip-features'])
        report['train_key_audit'] = audit_training_keys(prepared, scratch / 'train', preparation['splits']['train']['parts'])
        if any(report['train_key_audit'][key] != preparation['splits']['train'][key] for key in ('feeds', 'candidates')):
            raise ValueError('Preflight counts differ from prepared train metadata')
        (working / 'train-key-audit.json').write_text(json.dumps(report['train_key_audit'], indent=2))
        report['phase'] = 'training'
        save_report()

        def one_seed(seed, device, child):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
            output = working / f'seed-{seed}'
            options = ['train','--raw',prepared/'val','--features',prepared/'features/val',
                       '--prior-table',prepared/'priors/item_priors.parquet',
                       '--feature-manifest',code/'feature-manifest.json','--output',output,
                       '--pretrain-raw',scratch/'train','--pretrain-features',prepared/'features/train',
                       '--pretrain-prior-map',prior_map,'--stream-pretrain',
                       '--pretrain-epochs',pretrain_epochs,'--pretrain-learning-rate',0.0005,
                       '--history-limit',256,'--epochs',20,'--patience',6,'--batch-size',64,
                       '--learning-rate',0.0001,'--loss','listnet','--seed',seed,'--threads',2]
            (working / f'command-seed-{seed}.json').write_text(json.dumps(list(map(str, options)), indent=2))
            print(json.dumps({'seed':seed,'device':device,'state':'training'}),flush=True)
            with (working / f'train-seed-{seed}.log').open('w') as log:
                def logged(options, phase):
                    child([sys.executable,'-u',str(code/'neural_train.py'),*map(str,options)],
                          env=env,log=log,phase=phase)
                logged(options, 'training')
                logged(['predict','--raw',prepared/'test',
                    '--features',prepared/'features/test','--prior-table',prepared/'priors/item_priors.parquet',
                    '--checkpoint',output/'model.pt','--template',prepared/'sample_submission.parquet',
                    '--output',output/'submission.parquet','--threads',2], 'predicting')
            metrics=json.loads((output/'run.json').read_text())
            if metrics.get('state') != 'completed':
                raise ValueError(f'Seed {seed} exited without a completed training report')
            print(json.dumps({'seed':seed,'state':'completed','tuning':metrics['tuning'],'late':metrics['holdout']}),flush=True)
            return metrics

        def seed_state(seed, state, **details):
            if seed is not None:
                report['seed_states'].setdefault(str(seed), {}).update(state=state, **details)
            if state == 'failed':
                report.update(state='failed', failed_seed=seed, error=details.get('error'))
            save_report()

        outcomes = run_seed_jobs(seeds, devices, one_seed, on_state=seed_state)
        report['phase'] = 'ensemble'
        save_report()

        def ensemble(filename):
            keys=['feed_id','item_id']
            base=None
            rank_names=[]
            for seed in seeds:
                frame=pl.read_parquet(working/f'seed-{seed}'/filename).sort(keys,descending=[False,True])
                name=f'rank_{seed}'
                frame=frame.with_columns(pl.col('score').rank('ordinal').over('feed_id').cast(pl.Float64).alias(name))
                if base is None:
                    base=frame.drop('score')
                else:
                    if len(frame)!=len(base):
                        raise ValueError('Seed predictions have different coverage')
                    for column in ('target','tuning'):
                        if column in frame.columns:
                            check=base.select(*keys,column).join(frame.select(*keys,pl.col(column).alias('_other')),
                                                                 on=keys,how='left',validate='1:1')
                            if check['_other'].null_count() or not check.select((pl.col(column)==pl.col('_other')).all()).item():
                                raise ValueError(f'Seed validation metadata differs: {column}')
                    base=base.join(frame.select(*keys,name),on=keys,how='left',validate='1:1')
                    if base[name].null_count():
                        raise ValueError('Seed prediction keys differ')
                rank_names.append(name)
            base=base.with_columns(pl.mean_horizontal(rank_names).alias('_mean'))
            base=base.sort(['feed_id','_mean','item_id'],descending=[False,False,True]).with_columns(
                pl.int_range(1,pl.len()+1).over('feed_id').cast(pl.Float32).alias('score'))
            return base.drop(*rank_names,'_mean')

        validation=ensemble('validation_predictions.parquet')
        validation.write_parquet(working/'ensemble-validation.parquet',compression='zstd')
        report['ensemble']={}
        for label,is_tune in [('tuning',True),('late',False)]:
            frame=validation.filter(pl.col('tuning')==is_tune)
            report['ensemble'][label]=ranking_metrics(frame['feed_id'],frame['target'],frame['score'])
        write_submission(ensemble('submission.parquet'),prepared/'sample_submission.parquet',working/'submission-ensemble.parquet')
        report['per_seed']=[{'seed':seed,'selected_epoch':item['selected_epoch'],
                            'tuning':item['tuning'],'late':item['holdout']} for seed,item in zip(seeds,outcomes)]
        report['late_mean']=float(np.mean([item['holdout']['ndcg'] for item in outcomes]))
        report['late_std']=float(np.std([item['holdout']['ndcg'] for item in outcomes],ddof=1)) if len(seeds)>1 else None
        report['state']='completed'
        report['phase']='completed'
        save_report()
        print(json.dumps(report),flush=True)
    except BaseException as error:
        report['failed_phase'] = report.get('phase')
        report['state'] = 'failed'
        report['phase'] = 'failed'
        report.setdefault('error', repr(error))
        save_report()
        raise
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--archive-kernel", required=True)
    parser.add_argument("--prepared-kernel")
    parser.add_argument("--seeds", nargs="+", type=int, default=[666, 42, 2026])
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    args = parser.parse_args()
    if (args.stage == "train") != bool(args.prepared_kernel):
        parser.error("Training requires --prepared-kernel; preparation does not")
    if len(set(args.seeds)) != len(args.seeds) or args.pretrain_epochs < 1:
        parser.error("Use distinct seeds and positive pretrain-epochs")
    root = Path(__file__).resolve().parent
    names = ["neural_prepare.py", "features.py", "item_priors.py"]
    if args.stage == "train":
        names += ["neural_train.py", "neural_model.py", "neural_data.py", "neural_stream.py", "evaluate.py"]
    sources = {name: (root / name).read_text() for name in names}
    feature_manifest = json.loads((root / "solution/manifest.json").read_text())
    script = (f"sources = {sources!r}\nfeature_manifest = {feature_manifest!r}\n"
              f"stage = {args.stage!r}\nseeds = {args.seeds!r}\npretrain_epochs = {args.pretrain_epochs!r}\n" + RUNTIME)
    compile(script, "run.py", "exec")
    metadata = {"id": f"{args.owner}/{args.slug}", "title": args.slug.replace("-", " ").title(),
                "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": args.stage == "train", "enable_internet": False,
                "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [args.archive_kernel] + ([args.prepared_kernel] if args.prepared_kernel else [])}
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "run.py").write_text(script)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": metadata["id"], "script_sha256": hashlib.sha256(script.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
