"""Frozen transfer of source-trained item scores, with a matched choice within each slate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..exact_covisits.recent.evaluate import arrays as witness_flags
from ..implicit_action_als.matched import h32
from ..implicit_action_als.supervised_coverage.measure import counts
from ..target_guided_updates.consensus.evaluate import inputs
from ..target_guided_updates.evaluate import (
    FIT_END, TUNE_END, RAW, assess, compare, components, digest,
    merge, official_scorer, per_feed_ndcg,
)


HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-supervised-item-identity')
KEYS = ['feed_id', 'item_id']
GRID = (0., 1/32, 1/16, 1/8, 1/4, 1/2, 1., 2.)
PAIR_CONTRASTS = (
    ('raw_real', 'raw_pop'), ('raw_real', 'raw_sham'), ('raw_real', 'base'),
    ('raw_personal', 'raw_personal_sham'), ('pop', 'base'), ('real', 'base'),
    ('real', 'pop'), ('real', 'sham'), ('real', 'sham_fixed'),
)


def evaluate_inputs(path):
    d, baseline_meta = inputs()
    predictions = pl.read_parquet(path, columns=[*KEYS, 'popularity', 'personal', 'sham', 'npos'])
    canonical = pl.DataFrame({'feed_id': d['f'], 'item_id': d['i']})
    assert not canonical.is_duplicated().any()
    assert predictions.select(KEYS).cast(canonical.schema).equals(canonical)
    assert not predictions.null_count().to_numpy().any()
    graph_keys, old, recent = witness_flags('val')
    assert graph_keys.select(KEYS).cast(canonical.schema).equals(canonical)
    assert set(np.unique(old)) <= {0, 1} and set(np.unique(recent)) <= {0, 1}
    source = (pl.scan_parquet(str(RAW / '*.parquet')).select(*KEYS, 'category_id', 'target')
              .explode('item_id', 'category_id', 'target').sort(KEYS).collect())
    assert source.select(KEYS).cast(canonical.schema).equals(canonical)
    np.testing.assert_array_equal(source['target'], d['y'])
    d['cat'] = source['category_id'].to_numpy()
    d['state'] = old.astype(np.int8) + 2 * recent.astype(np.int8)
    for key in ('popularity', 'personal', 'sham', 'npos'):
        d[key] = predictions[key].to_numpy()
        assert np.isfinite(d[key]).all()
    assert d['npos'].dtype.kind in 'iu' and (d['npos'] >= 0).all()
    item_ids = np.load(WORK / 'all_positive_item.npy', mmap_mode='r')
    distinct_buyers = np.load(WORK / 'all_positive_degree.npy', mmap_mode='r')
    np.testing.assert_array_equal(d['npos'], counts(d['i'], item_ids, distinct_buyers))
    return d, dict(protected_base_sha256=baseline_meta['prior_sha256'],
                   official_judge_sha256=baseline_meta['judge_sha256'],
                   prediction_sha256=digest(path), checked_candidates=len(canonical))


def fit_weight(base, field, d):
    cal = d['prior']
    values = [
        float(per_feed_ndcg(d['f'][cal], d['y'][cal], merge(base[cal], field[cal], w))[1].mean())
        for w in GRID
    ]
    idx = int(np.argmax(values))
    return merge(base, field, GRID[idx]), dict(weight=GRID[idx], ndcg_grid=values)


def blend(d):
    f, b, cal = (d[k] for k in ('f', 'b', 'prior'))
    starts, sizes = components(f)
    assert cal[starts].sum() == 2524 and np.array_equal(cal, np.repeat(cal[starts], sizes))
    pop = d['popularity'].astype('f8')
    centred = pop - np.repeat(np.add.reduceat(pop, starts) / sizes, sizes)
    pop_scale = float(centred[cal].std())
    supported = d['npos'] > 0
    real = np.where(supported, d['personal'], 0.).astype('f8')
    sham = np.where(supported, d['sham'], 0.).astype('f8')
    personal_scale = float(np.sqrt(np.square(real[cal & supported]).mean()))
    assert np.isfinite([pop_scale, personal_scale]).all()
    raw = dict(raw_pop=pop, raw_personal=real, raw_personal_sham=sham,
               raw_real=pop+real, raw_sham=pop+sham)
    pop_fit, pop_meta = fit_weight(b, centred / max(pop_scale, 1e-8), d)
    real_scaled = real / max(personal_scale, 1e-8)
    sham_scaled = sham / max(personal_scale, 1e-8)
    real_fit, real_meta = fit_weight(pop_fit, real_scaled, d)
    sham_fit, sham_meta = fit_weight(pop_fit, sham_scaled, d)
    fixed = merge(pop_fit, sham_scaled, real_meta['weight'])
    for v in (real_fit, sham_fit, fixed):
        np.testing.assert_array_equal(v[~supported], pop_fit[~supported])
    meta = dict(popularity=pop_meta, personal=real_meta, sham=sham_meta,
                population_within_slate_sd=pop_scale, personal_rms_on_supported=personal_scale,
                supported_calibration_rows=int((cal & supported).sum()))
    return dict(base=b, pop=pop_fit, real=real_fit, sham=sham_fit, sham_fixed=fixed, **raw), meta


def choose_pairs(f, i, y, b, cat, state, npos, *, same_category=True):
    starts, sizes = components(f)
    order = np.lexsort((i, -b, f))
    groups = {'all': [], 'both_previously_positive': []}
    for start, size in zip(starts, sizes):
        rows = order[start:start+size]
        selected = {}
        for pos_rank in np.flatnonzero(y[rows] > 0):
            p = rows[pos_rank]
            for neg_rank in range(max(0, pos_rank-3), min(size, pos_rank+4)):
                q = rows[neg_rank]
                if y[q] or (cat[p] == cat[q]) != same_category or state[p] != state[q] or b[p] == b[q]:
                    continue
                x1, x2 = sorted((int(i[p]), int(i[q])))
                gap = abs(int(pos_rank) - neg_rank)
                priority = (gap, h32(int(f[p]) ^ h32(x1) ^ h32(233*x2)), x1, x2)
                for key in groups:
                    if key == 'both_previously_positive' and not (npos[p] > 0 and npos[q] > 0):
                        continue
                    if key not in selected or priority < selected[key][0]:
                        selected[key] = priority, p, q, gap
        for key, (_, p, q, gap) in selected.items():
            groups[key].append((p, q, gap))
    return {key: np.asarray(rows, dtype='i4').reshape(-1, 3) for key, rows in groups.items()}


def describe_pairs(pairs, score, f, item, y, cat, state):
    p, q, gap = pairs.T
    np.testing.assert_array_equal(f[p], f[q])
    assert np.unique(f[p]).size == len(p) and (y[p] == 1).all() and (y[q] == 0).all()
    assert np.array_equal(cat[p], cat[q]) and np.array_equal(state[p], state[q])
    signs = {k: np.sign(v[p].astype('f8') - v[q].astype('f8')) for k, v in score.items()}

    def accuracy(z):
        return dict(correct=int((z > 0).sum()), wrong=int((z < 0).sum()), ties=int((z == 0).sum()),
                    accuracy=float(((z > 0) + .5*(z == 0)).mean()) if len(z) else None)

    def difference(z, ref):
        return dict(wrong_to_correct=int(((ref < 0) & (z > 0)).sum()),
                    correct_to_wrong=int(((ref > 0) & (z < 0)).sum()),
                    tie_to_correct=int(((ref == 0) & (z > 0)).sum()),
                    tie_to_wrong=int(((ref == 0) & (z < 0)).sum()),
                    wrong_to_tie=int(((ref < 0) & (z == 0)).sum()),
                    correct_to_tie=int(((ref > 0) & (z == 0)).sum()))

    return dict(
        feeds=len(p), rank_gap_counts=np.bincount(gap, minlength=4)[1:].tolist(),
        selected_keys_sha256=hashlib.sha256(
            np.column_stack((f[p], item[p], item[q])).astype('<i8').tobytes()
        ).hexdigest(),
        old_new_state_counts=np.bincount(state[p], minlength=4).tolist(),
        both_real_scores_nonzero=int(((score['raw_personal'][p] != 0)
                                     & (score['raw_personal'][q] != 0)).sum()),
        unequal_real_scores=int((signs['raw_personal'] != 0).sum()),
        scores={k: accuracy(z) for k, z in signs.items()},
        per_state={str(s): {k: accuracy(z[state[p] == s]) for k, z in signs.items()} for s in range(4)},
        contrasts={a+'_vs_'+r: difference(signs[a], signs[r]) for a, r in PAIR_CONTRASTS},
    )


def coverage(npos, y, sizes):
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    return {threshold: dict(rows=int((npos >= threshold).sum()),
                            positives=int(y[npos >= threshold].sum()),
                            feeds=int(np.add.reduceat((npos >= threshold).astype('i4'), starts).astype(bool).sum()))
            for threshold in (1, 2, 5)}


def evaluate(path, output):
    d, provenance = evaluate_inputs(path)
    scores, calibration = blend(d)
    t = d['t']
    judge = official_scorer()
    cal = d['prior']
    for name, arm in (('pop', 'popularity'), ('real', 'personal'), ('sham', 'sham')):
        checked = assess(scores[name][cal], d['f'][cal], d['i'][cal], d['y'][cal], judge)
        observed = float(checked['summary']['ndcg'])
        np.testing.assert_allclose(observed, max(calibration[arm]['ndcg_grid']), atol=1e-12, rtol=0)
        calibration[arm]['official_ndcg'] = observed
    result = dict(provenance=provenance, grid=GRID, calibration=calibration, waves={})
    for wave, mask in (('early', (t > FIT_END) & (t <= TUNE_END)), ('late', t > TUNE_END)):
        f, i, y, cat, state, npos = (d[k][mask] for k in ('f', 'i', 'y', 'cat', 'state', 'npos'))
        scoped = {k: v[mask] for k, v in scores.items()}
        stats = {k: assess(v, f, i, y, judge) for k, v in scoped.items()}
        _, sizes = components(f)
        assert len(sizes) == {'early': 2069, 'late': 4811}[wave]
        np.testing.assert_allclose(stats['base']['ndcg'].mean(),
                                   {'early': .3836177174603258, 'late': .3829634213681394}[wave],
                                   atol=1e-12, rtol=0)
        pairs = choose_pairs(f, i, y, scoped['base'], cat, state, npos)
        assert (npos[pairs['both_previously_positive'][:, :2]] > 0).all()
        contrasts = list(dict.fromkeys((*PAIR_CONTRASTS,
                                        ('raw_pop', 'base'), ('raw_sham', 'base'),
                                        ('sham', 'base'), ('sham_fixed', 'base'))))
        report = dict(
            feeds=len(sizes), candidate_rows=len(f), positives=int(y.sum()),
            coverage=coverage(npos, y, sizes),
            nonzero_personal_rows=int(np.count_nonzero(scoped['raw_personal'])),
            positives_with_nonzero_personal=int(y[scoped['raw_personal'] != 0].sum()),
            ndcg={k: float(v['summary']['ndcg']) for k, v in stats.items()},
            contrasts={a+'_vs_'+r: compare(stats[a], stats[r], y) for a, r in contrasts},
            matched={k: describe_pairs(rows, scoped, f, i, y, cat, state) for k, rows in pairs.items()},
        )
        print(wave, {k: report['contrasts']['real_vs_'+k]['delta']
                     for k in ('base', 'pop', 'sham', 'sham_fixed')}, flush=True)
        result['waves'][wave] = report
    if path.resolve() == (WORK/'values-val.parquet').resolve():
        result['validation_raw_replay'] = audit_export(path)
    tmp = output.with_suffix('.partial')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(output)
    return result


def audit_export(path):
    """Rebuild sampled scores in float64 from raw user rows, item weights and the donor mapping."""
    stored = pl.read_parquet(path)
    rng = np.random.default_rng(729053)
    npos = stored['npos'].to_numpy()
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(g), 96, replace=False) for g in
                                   (npos == 0, npos == 1, npos >= 2)]))
    sample = stored[rows]
    users = (pl.scan_parquet(str(RAW/'*.parquet')).select('feed_id', 'user_embedding')
             .filter(pl.col('feed_id').is_in(sample['feed_id'].unique().implode())).collect())
    frame = sample.join(users, on='feed_id', how='left', validate='m:1', maintain_order='left')
    assert frame.select(KEYS).equals(sample.select(KEYS))
    user = np.asarray(frame['user_embedding'].to_list(), dtype='f8')
    user /= np.linalg.norm(user, axis=1, keepdims=True).clip(1)
    directory = WORK/'full'

    def weight(key):
        return np.load(directory/(key+'.npy'), mmap_mode='r')

    arrays = {k: weight(k) for k in ('item', 'mean', 'projection', 'audience', 'bias', 'personal', 'sham')}
    ids = arrays['item']
    raw_id = frame['item_id'].to_numpy()
    ix = np.searchsorted(ids, raw_id).clip(0, len(ids)-1)
    known = ids[ix] == raw_id
    z = (user - arrays['mean']) @ arrays['projection'].astype('f8')
    audience = arrays['audience'][ix].astype('f8')
    use = (sample['npos'].to_numpy() > 0) & known
    reconstructed = {'popularity': np.where(known, arrays['bias'][ix], 0.)}
    for name, indices in (('personal', ix), ('sham', arrays['sham'][ix])):
        score = ((z-audience) * arrays['personal'][indices].astype('f8')).sum(axis=1)
        reconstructed[name] = np.where(use, score, 0.)
    errors = {}
    for name, expected in reconstructed.items():
        raw = sample[name].to_numpy()
        np.testing.assert_allclose(raw, expected, rtol=2e-5, atol=5e-7)
        errors[name] = float(np.abs(raw-expected).max())
    return dict(sampled_rows=len(rows), sampled_feeds=sample['feed_id'].n_unique(),
                sampled_nonzero_personal=int(np.count_nonzero(sample['personal'].to_numpy())),
                max_absolute_fp64_replay_error=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores', type=Path, default=WORK/'values-val.parquet')
    parser.add_argument('--output', type=Path, default=HERE/'results.json')
    args = parser.parse_args()
    evaluate(args.scores, args.output)
