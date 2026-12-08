"""Statically inspect the two notebooks and test a necessary condition for E125b to be the E125 parent."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


HERE = Path(__file__).resolve().parent
KEYS = ['feed_id', 'item_id']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive(path):
    with ZipFile(path) as z:
        notebooks = [name for name in z.namelist() if name.endswith('.ipynb')]
        if len(notebooks) != 1:
            raise ValueError(f'One recipe notebook expected in {path.name}')
        cells = json.loads(z.read(notebooks[0]))['cells']
        recipe = next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith('cfg = json.loads'))
        value = ast.parse(recipe).body[0].value.args[0]
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            raise ValueError('Expected a literal notebook configuration')
        files = z.namelist()
        hashes = {name.rsplit('/',1)[-1]:hashlib.sha256(z.read(name)).hexdigest() for name in files
                  if name.endswith(('/run_blend.py', '/run_nn.py', '/model.py', '/data.py', '/io_utils.py'))}
        return dict(file=path.name, sha256=digest(path), members=len(files), notebook=notebooks[0],
                    stored_cell_outputs=sum(len(c.get('outputs', [])) for c in cells),
                    non_code_members=[f for f in files if not f.endswith(('.ipynb','.py'))],
                    core_source_sha256=hashes, config=json.loads(value.value))


def stats(values):
    return dict(zip(('min','p05','p50','p95','p99','max'), np.quantile(values,[0,.05,.5,.95,.99,1]).tolist()))


def audit(e155_zip, e125_zip, output):
    a155, a125 = archive(e155_zip), archive(e125_zip)
    c = a155['config']
    if (len(c['parents']) != 20 or len(set(c['parents'])) != 20 or c['parents'].count('E125') != 1
            or c['how'] != 'z' or c.get('search') or c.get('weights') or c['parents'][0] != 'E077'):
        raise ValueError('The numerical bound assumes the E155 equal-weight config and E077 tie breaker')
    records = json.loads((output.parent/'comparison.json').read_text())
    paths = {k:Path(records['parents'][k]['file']) for k in ('E155','E125b')}
    aligned, hashes = {}, {}
    for k,path in paths.items():
        hashes[k] = digest(path)
        if hashes[k] != records['parents'][k]['sha256']:
            raise ValueError(f'Input checksum mismatch for {k}')
        aligned[k] = pl.read_parquet(path).sort(KEYS)
    a, b = aligned.values()
    if len(a) != records['rows'] or not a.select(KEYS).equals(b.select(KEYS)) or a.select(KEYS).n_unique()!=len(a):
        raise ValueError('Candidate keys differ from the two previously template-verified test files')
    f = a['feed_id'].to_numpy()
    starts = np.r_[0,np.flatnonzero(f[1:] != f[:-1]) + 1]
    n = np.diff(np.r_[starts,len(a)])
    if len(n) != records['feeds']:
        raise ValueError('Feed roster differs')

    def mean(x):
        return np.add.reduceat(x, starts) / n

    def std(x):
        centered = x - np.repeat(mean(x), n)
        return np.sqrt(mean(centered**2))

    x, y = (frame['score'].to_numpy().astype('f8') for frame in (a, b))
    mu, sigma = mean(y), std(y)
    z = (y-np.repeat(mu,n))/np.repeat(sigma + 1e-6,n)
    residual = std(x - z/20)
    # Rank fractions (i+0.5)/n are a permutation even when E077 has tied scores.
    # Their population SD is sqrt((1-1/n²)/12) and their mean is exactly 0.5.
    bound = 19/20 + 1e-4 * np.sqrt((1 - 1/n**2) / 12)
    margin = bound - residual
    tight = int(np.argmin(margin))
    by_size = {}
    for lo,hi in [(1,5),(6,10),(11,20),(21,50),(51,100),(101,300)]:
        selected = (lo<=n)&(n<=hi)
        if selected.any():
            by_size[f'{lo}-{hi}'] = dict(feeds=int(selected.sum()), residual_std=stats(residual[selected]),
                                         min_bound_minus_std=float(margin[selected].min()),
                                         violations=int((margin[selected]<0).sum()))
    report = dict(archives={'E155':a155,'E125':a125}, test_sha256=hashes, feeds=len(n), rows=len(f),
                  validation_provenance={
                      'source_split':'open_split("val"), full official val by default',
                      'needed_files':['E155/val_preds.parquet','val_preds.parquet from the exact E125b run'],
                      'local_forecast_files_found':False,
                      'builtin_early_late':'Notebook metrics use a median timestamp split, distinct from the project waves.',
                      'runtime_code_identity':'Kaggle bootstrap searches avito-mlcup-2026-code. The notebooks contain no completed run output.'},
                  lineage={'E125':'Named E155 parent with weight 1/20. Its own E078 parent setting is for metric comparison.',
                           'E125b':'Test file only. The supplied E125 notebook declares experiment E125.',
                           'E155_formula':'Mean of 20 within-feed z scores with population SD + 1e-6 denominator; add 1e-4 times E077 fractional rank, cast to float32.'},
                  E155_feed_signature={'mean':stats(mean(x)), 'max_abs_error_vs_0.00005':float(abs(mean(x)-.00005).max()),
                                       'std':stats(std(x))},
                  necessary_condition=dict(
                      hypothesis='E125b test scores are the E125 scores used for one of the twenty votes.',
                      mathematical_bound='std(E155 - z(E125b)/20) <= 19/20 + 1e-4*sqrt((1-1/n^2)/12) before roundoff',
                      arithmetic='Float64 audit of stored Float32 scores. No slack in the displayed bound.',
                      residual_std=stats(residual), plain_std_above_0_95=int((residual>.95).sum()),
                      violations=int((margin<0).sum()), min_candidate_count=int(n.min()), max_candidate_count=int(n.max()),
                      tightest_feed=dict(feed_id=int(f[starts[tight]]),n=int(n[tight]),std=float(residual[tight]),
                                         upper=float(bound[tight]),margin=float(margin[tight])),
                      by_size=by_size,
                      interpretation='Passing this inequality is compatible with membership but does not establish identity.'))
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(report,indent=2)+'\n')
    pending.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e155-zip', type=Path, required=True)
    parser.add_argument('--e125-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=HERE/'external-20pct/archive-audit.json')
    args = parser.parse_args()
    audit(args.e155_zip,args.e125_zip,args.output)
