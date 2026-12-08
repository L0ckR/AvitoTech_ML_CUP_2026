"""Wait for the existing r02 download, verify it and preserve inference artifacts locally."""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = Path('/tmp/avito-fulltrain/results/train-r02')
BASELINE = ROOT / 'solution/history-neural-production/validation_predictions.parquet'
COMPARE = HERE / 'comparison-r02'
SOLUTION = ROOT / 'solution/history-neural-fulltrain-r02'
STATUS = HERE / 'collection-r02.json'
KERNEL = 'locker222/avito-neural-full-seeds-r02-20261117'
SEEDS = (666, 42, 2026)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def status(state, **fields):
    tmp = STATUS.with_suffix('.tmp')
    value = {'state': state, 'updated_at': datetime.now(timezone.utc).isoformat(), **fields}
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(STATUS)


def compare():
    if not COMPARE.exists():
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            dest = Path(tmp) / 'comparison'
            subprocess.run([sys.executable, str(HERE / 'compare.py'), '--main', str(MAIN),
                            '--baseline', str(BASELINE), '--output', str(dest)], check=True, cwd=ROOT)
            dest.rename(COMPARE)
    report = read(COMPARE / 'results.json')
    if report['state'] != 'completed' or not report['test_ensemble_bit_exact_reconstruction']:
        raise ValueError('Independent comparison is incomplete')
    return report


def preserve(report):
    files = ['campaign.json', 'ensemble-validation.parquet', 'submission-ensemble.parquet']
    for seed in SEEDS:
        files += [f'seed-{seed}/{file}' for file in ['model.pt', 'pretrained.pt', 'run.json']]
    expected = {Path(item['path']).resolve(): item['sha256'] for item in report['inputs']}
    if SOLUTION.exists():
        for name in files:
            if digest(SOLUTION / name) != expected[(MAIN / name).resolve()]:
                raise ValueError(f'Existing artifact differs from verified result: {name}')
        return
    with tempfile.TemporaryDirectory(dir=SOLUTION.parent) as tmp:
        dst = Path(tmp) / 'artifacts'
        for name in files:
            artifact = dst / name
            artifact.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(MAIN / name, artifact)
            if digest(artifact) != expected[(MAIN / name).resolve()]:
                raise ValueError(f'Copied artifact differs from verified result: {name}')
        dst.rename(SOLUTION)


def collect():
    status('waiting_for_download', kernel=KERNEL)
    while True:
        execution = read(HERE / 'execution.json')
        if execution['state'] == 'failed':
            raise RuntimeError(f"Kaggle campaign failed: {execution.get('error', 'see execution.json')}")
        if execution['state'] == 'completed':
            break
        time.sleep(45)
    stage = execution['stages'][-1]
    if stage['id'] != KERNEL or stage['status'] != 'COMPLETE' or Path(stage['local_output']).resolve() != MAIN:
        raise ValueError('Incorrect kernel or download directory')
    campaign = read(MAIN / 'campaign.json')
    counts = {'parts': 512, 'feeds': 3151208, 'candidates': 246745836}
    audit = campaign['train_key_audit']
    if audit['state'] != 'passed' or any(audit[key] != value for key, value in counts.items()):
        raise ValueError('Unexpected production key audit')
    for seed in SEEDS:
        history = read(MAIN / f'seed-{seed}/run.json')['pretraining']['history']
        if len(history) != 1 or history[0]['counts'] != counts:
            raise ValueError(f'Incomplete production epoch for seed {seed}')
    status('comparing', kernel=KERNEL)
    report = compare()
    preserve(report)
    status('completed', comparison=str((COMPARE / 'results.json').relative_to(ROOT)),
           artifacts=str(SOLUTION.relative_to(ROOT)), submission_sha256=report['test']['sha256'],
           choice_by_tuning_only=report['choice_by_tuning_only'])


if __name__ == '__main__':
    lock_file = Path(tempfile.gettempdir()) / ('avito-fulltrain-r02-collection-' + str(os.getuid()) + '.lock')
    with lock_file.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Collection is already active')
        try:
            collect()
        except Exception as error:
            status('failed', error=str(error), execution='execution.json')
            raise
