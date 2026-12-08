"""Package an early-selected local model with the fixed external weights tested on ODS."""
import argparse
import json
from pathlib import Path
from .mixer import OUT
from ..fdx_transfer import external_mix

def release(stage):
    verified=json.loads((external_mix.HERE/'external-20pct/comparison.json').read_text())
    parents=verified['parents']
    dst=OUT/stage/'external'
    for k in ('E155','E125b'):
        external_mix.checked(Path(parents[k]['file']),parents[k]['sha256'])
    external_mix.run(*(Path(parents[k]['file']) for k in ('E155','E125b')), dst, (80,10,10),
                     leader_path=OUT/stage/'submission.parquet')
    result=json.loads((dst/'comparison.json').read_text())
    print(result['submission'],result['submission_sha256'],result['rows'],flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage')
    release(args.parse_args().stage)
