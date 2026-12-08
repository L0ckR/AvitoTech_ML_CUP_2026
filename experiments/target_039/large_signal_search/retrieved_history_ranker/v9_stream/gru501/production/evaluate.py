"""Audit the 28-input seed-501 GRU against the released two-seed SWA512 ensemble."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/tmp/avito-retrieved-history-ranker/v9-stream')
SMOKE_FEEDS = Path('/tmp/avito-sequential-transducer/val/000/feed.npy')
SMOKE_FEEDS_SHA = '0daa990166e42254c5e4d22d0fbe5f80ae14e63ce5ab971fcc7af0d1a26744de'
SWA_SUBMISSION_SHA = 'cba3ea669166abdb8fd8b4c226e96dd83cfe4ebbbb791c9058bc023f31a570f8'
SWA_FORECAST_SHA = '2d1ec5e4aca081a7c8e3ee1303ac184246b456fbc96905a694443521aa243872'
CAL_WEIGHTS = (0., 1/16, 1/8, 1/4)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cpu_mask(d):
    """Return the frozen whole-feed mask of native validation shard 000 in canonical order."""
    if sha(SMOKE_FEEDS) != SMOKE_FEEDS_SHA:
        raise ValueError('The frozen native smoke roster changed')
    feeds = np.load(SMOKE_FEEDS, allow_pickle=False)
    mask = np.isin(d['f'][d['off'][:-1]], feeds)
    if mask.sum() != 218 or np.diff(d['off'])[mask].sum() != 18461:
        raise ValueError('Unexpected smoke subset coverage')
    return mask


def read(path):
    return json.loads(path.read_text())


def baseline(keys, off, d):
    import polars as pl
    from .... import evaluate as ev
    from ....weight_average import evaluate as study

    folder = HERE.parents[2] / 'weight_average'
    released = read(folder / 'progress-512.json')
    submission = folder / 'submission-graph-mean-pool-512.parquet'
    source = ROOT.parent / 'weight-average' / '512-val.parquet'
    if not (released['release']['sha256'] == sha(submission) == SWA_SUBMISSION_SHA
            and released['selected'] == 'mean' and released['weight'] == .5):
        raise ValueError('Unexpected SWA512 checkpoint ensemble or released artifact')
    if sha(source) != SWA_FORECAST_SHA or read(source.with_suffix('.json'))['sha256'] != SWA_FORECAST_SHA:
        raise ValueError('Unexpected SWA512 validation forecast')
    table = pl.read_parquet(source, columns=[*ev.KEY, 'mean42', 'mean666'])
    if not table.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError('SWA512 key order differs from the official roster')
    pool = study.raw_model({k: table[k].to_numpy() for k in ('mean42', 'mean666')}, 'mean', 'pool', off)
    parent = ev.parent_validation(d, read(ev.kernel.HERE / 'submission.json'))
    raw = ev.mixture(parent, pool, ev.standardized(parent, off), ev.standardized(pool, off), .5)
    expected = {name: released['waves'][name]['ndcg']['mean'] for name in ev.GROUPS}
    return raw, expected


def native_scores(job, key, keys, feeds, mode):
    from .... import evaluate as ev

    file = job / f'{key}-val.parquet'
    receipt = read(job / f'{key}-val.json')
    if sha(job / f'{key}.pt') != receipt['ckpt_sha'] or sha(file) != receipt['pred_sha']:
        raise ValueError('Checkpoint or forecast differs from native prediction receipt')
    counts = [receipt[k] for k in ('candidates', 'rows') if k in receipt]
    if not counts or any(n != len(keys) for n in counts) or receipt.get('feeds', feeds) != feeds:
        raise ValueError('Unexpected candidate/feed count in native receipt')
    if receipt.get('split', 'val') != 'val':
        raise ValueError('Expected validation predictions')
    if mode != 'self-check' and (receipt['index'] != key or receipt['seed'] != 501
                                 or receipt['protocol_sha256'] != sha(HERE / 'protocol.md')):
        raise ValueError('Unexpected native checkpoint milestone, seed or training protocol')
    if mode == 'self-check' and (key != 16 or receipt['pred_sha'] !=
                                 'ae09737bd74e62797f2464e5d84dabf85319d8e5c29f3ead685ddf4eb8570ccc'):
        raise ValueError('The evaluator check uses the frozen seed-23/16-shard forecast')
    return ev.keyed_scores(file, keys), receipt


def key_trace(f, i):
    """Hash sorted row-major (feed_id,item_id) pairs as little-endian signed int64."""
    digest = hashlib.sha256()
    for start in range(0, len(f), 65536):
        rows = slice(start, start + 65536)
        digest.update(np.column_stack((f[rows], i[rows])).astype('<i8', copy=False).tobytes())
    return digest.hexdigest()


def calibrate(base, raw, zb, zr, f, i, y, judge):
    """Only calibration rows enter this function. First maximum wins ties."""
    from .... import evaluate as ev

    grid = {}
    for w in CAL_WEIGHTS:
        score = ev.mixture(base, raw, zb, zr, w)
        if w == 0 and not np.array_equal(base, score):
            raise ValueError('Weight zero changed the released score')
        checked = ev.assess(score, f, i, y, judge)
        # assess verifies this canonical feed-ordered average against the official
        # scorer. A fixed reduction also preserves exact ties between mixtures.
        grid[w] = float(checked['ndcg'].mean())
    return max(grid, key=grid.get), grid


def evaluate(job, key, mode):
    import polars as pl
    from .... import evaluate as ev
    from ...complement16 import check as prior
    from ...packed61.evaluate import shuffled_z

    if sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError('The official validation dataset changed')
    with np.load(ev.DATA, allow_pickle=False) as loaded:
        d = {name: loaded[name] for name in ('f', 'i', 'y', 'off', 'b', 't', *ev.GROUPS)}
    ev.validate_groups(d)
    off = d['off']
    full_keys = pl.DataFrame({'feed_id': d['f'], 'item_id': d['i']})
    original, expected = baseline(full_keys, off, d)
    judge = ev.official_scorer()
    if mode == 'smoke':
        for name in ev.GROUPS:
            refrows = np.repeat(d[name], np.diff(off))
            ref = ev.assess(original[refrows], *(d[k][refrows] for k in ('f', 'i', 'y')), judge)
            np.testing.assert_allclose(ref['summary']['ndcg'], expected[name], atol=1e-12, rtol=0)
    feeds = cpu_mask(d) if mode == 'smoke' else np.ones(len(off) - 1, bool)
    rows = np.repeat(feeds, np.diff(off))
    f, i, y = (d[k][rows] for k in ('f', 'i', 'y'))
    raw, receipt = native_scores(job, key, full_keys.filter(rows), int(feeds.sum()), mode)
    base = original[rows]
    lengths = np.diff(off)[feeds]
    subset_off = np.r_[0, lengths.cumsum()]
    zb, zr = (ev.standardized(a, subset_off) for a in (base, raw))
    whole = np.zeros(len(original), dtype=zr.dtype)
    whole[rows] = zr
    zs = shuffled_z(whole, off)[rows]
    zero_real = ev.mixture(base, raw, zb, zr, 0.)
    zero_sham = ev.mixture(base, zs, zb, zs, 0.)
    np.testing.assert_array_equal(zero_real, base)
    np.testing.assert_array_equal(zero_sham, base)
    groups = {name: np.repeat(d[name][feeds], lengths) for name in ev.GROUPS}
    c = groups['cal']
    weight, grid = calibrate(base[c], raw[c], zb[c], zr[c], f[c], i[c], y[c], judge)
    real = ev.mixture(base, raw, zb, zr, weight)
    sham = ev.mixture(base, zs, zb, zs, weight)
    waves, standalone = {}, {}
    for name, group in {'all': slice(None), **groups}.items():
        ff, ii, yy = f[group], i[group], y[group]
        scored = {k: ev.assess(values[group], ff, ii, yy, judge) for k, values in dict(swa512=base, model=raw).items()}
        if weight == 0:
            scored.update(real=scored['swa512'], shuffled=scored['swa512'])
        else:
            scored.update(real=ev.assess(real[group], ff, ii, yy, judge),
                          shuffled=ev.assess(sham[group], ff, ii, yy, judge))
        ndcg = {k: v['summary']['ndcg'] for k, v in scored.items()}
        if mode != 'smoke' and name in expected:
            np.testing.assert_allclose(ndcg['swa512'], expected[name], atol=1e-12, rtol=0)
        standalone[name] = dict(feeds=len(scored['model']['ndcg']), candidates=len(ff), ndcg=ndcg['model'])
        waves[name] = dict(feeds=standalone[name]['feeds'], candidates=len(ff), keys_sha=key_trace(ff, ii), ndcg=ndcg,
                           real_vs_swa512=prior.summary(scored['real'], scored['swa512'], yy),
                           shuffled_vs_swa512=prior.summary(scored['shuffled'], scored['swa512'], yy),
                           real_vs_shuffled=prior.summary(scored['real'], scored['shuffled'], yy))
    if mode == 'self-check':
        ref = read(job / f'{key}-comparison.json')
        for name, native in standalone.items():
            np.testing.assert_allclose(native['ndcg'], ref['waves'][name]['native_v9'], rtol=0, atol=1e-12)
    full_comparison = waves.pop('all')
    return dict(mode=mode, end=key, job=str(job.resolve()), feeds=int(feeds.sum()), candidates=len(f),
                keys_sha=key_trace(f, i), protocol_sha=sha(HERE / 'evaluation.md'), validation_data_sha=ev.DATA_SHA,
                native_protocol_sha=receipt.get('protocol_sha256'), evaluator_sha=sha(Path(__file__)),
                checkpoint_sha=receipt['ckpt_sha'], prediction_sha=receipt['pred_sha'],
                swa512_submission_sha=SWA_SUBMISSION_SHA, swa512_forecast_sha=SWA_FORECAST_SHA,
                swa512_full_wave_verification=expected, permutation_seed=prior.SEED, permutation_sha=prior.PERMUTATION_SHA,
                zero_weight_exact=True, calibration_grid=grid, weight=weight, standalone=standalone,
                full_comparison=full_comparison, waves=waves)


def save(path, result):
    with NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--job', type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--self-check', action='store_true')
    group.add_argument('--end', type=int, choices=(128, 512))
    args = cli.parse_args()
    if args.self_check:
        job, mode, key = ROOT / 'v9-adam23-gpu', 'self-check', 16
    elif args.smoke:
        job, mode, key = ROOT / 'gru501-cvnd-cpu', 'smoke', 'cpu'
    else:
        job, mode, key = ROOT / 'gru501-cvnd', 'production', args.end
    job = args.job or job
    result = evaluate(job, key, mode)
    if mode != 'self-check':
        save(job / f'metrics-{key}.json', result)
        save(HERE / f'results-{key}.json', result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
