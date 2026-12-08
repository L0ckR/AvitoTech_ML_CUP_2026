"""Package the two user-selected studies after the full-train dependency."""

import argparse
import base64
import hashlib
import json
from pathlib import Path


RUNTIME = r'''
import base64
import hashlib
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',POLARS_MAX_THREADS='2',OMP_NUM_THREADS='2')
code=Path('/tmp/avito-hypotheses-code')
working=Path('/kaggle/working')
started=time.monotonic()
for name,source in sources.items():
    path=code/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(source)
bundle=code/'tree-bundle'
bundle.mkdir()
for name,encoded in assets.items():
    (bundle/name).write_bytes(base64.b64decode(encoded))
(working/'source-hashes.json').write_text(json.dumps({name:hashlib.sha256(source.encode()).hexdigest()
                                                   for name,source in sources.items()},indent=2))
archive,=Path('/kaggle/input').rglob('competition.zip')
prior_map,=Path('/kaggle/input').rglob('prior-map.json')
main_report,=Path('/kaggle/input').rglob('campaign.json')
prepared,main=prior_map.parent,main_report.parent
campaign=json.loads(main_report.read_text())
if campaign['state']!='completed' or campaign['seeds']!=[666,42,2026]:
    raise ValueError('The full-train three-seed campaign must finish first')
scratch=Path('/tmp/avito-hypothesis-raw')
subprocess.run([sys.executable,'-u',str(code/'neural_prepare.py'),'--archive',str(archive),
                '--output',str(scratch),'--splits','train','--skip-priors','--skip-features'],check=True)
import torch
import numpy as np
import polars as pl
if not torch.cuda.is_available():
    raise RuntimeError('The selected studies require Kaggle CUDA')
devices=queue.Queue()
for i in range(min(2,torch.cuda.device_count())):
    devices.put(i)
commands={
    'h1':[str(code/'h1/run.py'),'--prepared',str(prepared),'--main-run',str(main),
          '--tree-bundle',str(bundle),'--output',str(working/'h1'),'--threads','2'],
    'h2':[str(code/'h2/run.py'),'--main-root',str(main),'--train-raw',str(scratch/'train'),
          '--val-raw',str(prepared/'val'),'--test-raw',str(prepared/'test'),
          '--val-features',str(prepared/'features/val'),'--test-features',str(prepared/'features/test'),
          '--prior-table',str(prepared/'priors/item_priors.parquet'),
          '--template',str(prepared/'sample_submission.parquet'),'--output',str(working/'h2'),'--device','cuda']}
report={'state':'running','main_campaign_sha256':hashlib.sha256(main_report.read_bytes()).hexdigest(),
        'hypotheses':['h1','h2'],'commands':commands,'dependencies':dependencies,
        'created_at':datetime.now(timezone.utc).isoformat(),
        'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'polars':pl.__version__},
        'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
(working/'hypotheses.json').write_text(json.dumps(report,indent=2))

def execute(name):
    device=devices.get()
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTHONPATH=str(code))
        print(json.dumps({'hypothesis':name,'state':'training','device':device}),flush=True)
        with (working/f'{name}.log').open('w') as log:
            process=subprocess.Popen([sys.executable,'-u',*commands[name]],env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{name}] {line.rstrip()}',flush=True)
            if process.wait():
                raise RuntimeError(f'{name} failed; inspect {name}.log')
        print(json.dumps({'hypothesis':name,'state':'completed'}),flush=True)
    finally:
        devices.put(device)

with ThreadPoolExecutor(max_workers=devices.qsize()) as pool:
    list(pool.map(execute,['h1','h2']))
subprocess.run([sys.executable,'-u',str(code/'joint_analysis.py'),'--h1',str(working/'h1/per_feed.parquet'),
                '--h2',str(working/'h2/per_feed.parquet'),'--output',str(working/'comparison')],check=True)
report['state']='completed'
report['elapsed_s']=round(time.monotonic()-started,2)
report['comparison']=json.loads((working/'comparison/results.json').read_text())
(working/'hypotheses.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'state':'completed','decisions':report['comparison']['decisions']}),flush=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--archive-kernel", required=True)
    parser.add_argument("--prepared-kernel", required=True)
    parser.add_argument("--main-kernel", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    modules = ["neural_prepare.py", "neural_data.py", "neural_model.py", "neural_train.py", "neural_stream.py",
               "features.py", "item_priors.py", "evaluate.py"]
    sources = {name: (root / name).read_text() for name in modules}
    experiments = root / "experiments/neural_hypotheses_20261117"
    for name in ("joint_analysis.py", "h1/run.py", "h1/h1_features.py", "h1/protocol.json",
                 "h2/run.py", "h2/history_status.py", "h2/protocol.json"):
        sources[name] = (experiments / name).read_text()
    assets = {name: base64.b64encode((root / "solution" / name).read_bytes()).decode()
              for name in ("catboost.cbm", "lightgbm.txt", "manifest.json", "report.json")}
    dependencies = [args.archive_kernel, args.prepared_kernel, args.main_kernel]
    script = f"sources={sources!r}\nassets={assets!r}\ndependencies={dependencies!r}\n" + RUNTIME
    compile(script, "run.py", "exec")
    metadata = {"id": f"{args.owner}/{args.slug}", "title": args.slug.replace("-", " ").title(),
                "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": True, "enable_internet": False, "dataset_sources": [], "competition_sources": [],
                "kernel_sources": dependencies}
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / "run.py").write_text(script)
    (args.directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": metadata["id"], "script_bytes": len(script.encode()),
                      "script_sha256": hashlib.sha256(script.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
