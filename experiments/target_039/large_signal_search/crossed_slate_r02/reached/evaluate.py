"""Evaluate r02 trained on witnessed alternatives and a geometry-matched risk set."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

from ...supervised_item_identity.crossed_context.evaluate import save
from ...supervised_item_identity.evaluate import GRID, KEYS, fit_weight
from ...supervised_item_identity.trajectory_choice.evaluate import extended
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import (
    FIT_END, TUNE_END, assess, components, digest, merge, official_scorer,
)
from ..evaluate import CHECKPOINT, HASH, WORK, read


HERE = Path(__file__).resolve().parent
VALUES = Path('/tmp/avito-crossed-slate-r02-reached/values-val.parquet')
EXPECTED = {'early': (2069, .3836177174603258), 'late': (4811, .3829634213681394)}


def source_support(root):
    """Measure engagement balance separately from matched display geometry."""
    def array(key):
        return np.load(root/(key+'.npy'), mmap_mode='r')
    offs, labels, items, positions = (array(k) for k in ('off', 'label', 'iid', 'pos'))
    groups = {}
    user_sets = []
    for arm in ('reached', 'matched'):
        for cat in ('same', 'diff'):
            name = f'early-{arm}-{cat}'
            with np.load(root/(name+'.npz')) as z:
                rows, gids, shown = z['roster'], z['gids'], z['positions']
            user_sets.append(rows[:, 4:6].ravel())
            other = np.zeros((len(rows), 2), dtype='i4')
            below = np.zeros_like(other)
            for row, (roster, feeds, alternatives) in enumerate(zip(rows, gids, shown)):
                for buyer, (feed, pair_pos) in enumerate(zip(feeds, alternatives)):
                    sl = slice(offs[feed], offs[feed+1])
                    pos, iid = positions[sl], items[sl]
                    end = pos.max()
                    mask = (labels[sl] > 0) & (pos > 0) & (pos < end) & ((end >= 30) | (pos != end-2))
                    mask &= (iid != roster[0]) & (iid != roster[1])
                    other[row, buyer] = np.sum(mask)
                    below[row, buyer] = np.sum(mask & (pos > pair_pos.max()))
            both = np.all(other > 0, axis=1)
            witnessed = np.all(below > 0, axis=1)
            assert np.all(witnessed) if arm == 'reached' else not np.any(witnessed)
            groups[name] = dict(assignments=len(rows),buyers_with_another_positive=int((other>0).sum()),
                                both_buyers_with_another_positive=int(both.sum()),fraction_both=float(both.mean()),
                                both_buyers_witnessed_below=int(witnessed.sum()),mean_other_positive_per_buyer=float(other.mean()),
                                source_assignment_file_sha256=digest(root/(name+'.npz')))
    all_users = np.concatenate(user_sets)
    assert len(np.unique(all_users)) == len(all_users)
    return dict(unique_buyers=len(all_users),groups=groups)


def raw_predictions(path, key):
    frame = pl.read_parquet(path).rename({'reached': 'real'}).sort(KEYS)
    assert len(frame) == len(key) == 1_389_971
    assert frame.select(KEYS).cast(key.schema).equals(key) and not key.is_duplicated().any()
    names = ['base', 'real', 'matched']
    if 'shuffled' in frame.columns:
        names.append('shuffled')
    assert not frame.select(names).null_count().to_numpy().any()
    raw = {name: frame[name].to_numpy().astype('f8') for name in names}
    assert all(np.isfinite(values).all() for values in raw.values())
    native = WORK / 'base-val.parquet'
    old = pl.read_parquet(native).sort(KEYS)
    assert old.select(KEYS).cast(key.schema).equals(key)
    assert digest(CHECKPOINT) == HASH and digest(native) == read(HERE.parent/'native-parity.json')['native_base_file_sha256']
    np.testing.assert_array_equal(raw['base'], old['base'])
    return raw


def evaluate(path):
    d, meta = inputs()
    b, f, i, y, t, cal = [d[k] for k in ('b', 'f', 'i', 'y', 't', 'prior')]
    raw = raw_predictions(path, pl.DataFrame({'feed_id': f, 'item_id': i}))
    arms = [k for k in raw if k != 'base']
    controls = [k for k in arms if k != 'real']
    starts, sizes = components(f)
    assert int(cal[starts].sum()) == 2524 and np.array_equal(cal, np.repeat(cal[starts], sizes))
    fields = {}
    rms = {}
    for k in arms:
        delta = raw[k] - raw['base']
        centered = delta - np.repeat(np.add.reduceat(delta, starts)/sizes, sizes)
        fields[k] = centered
        rms[k] = float(np.sqrt((np.add.reduceat(centered**2, starts)/sizes)[cal[starts]].mean()))
    for k in arms:
        fields[k] /= max(rms['real'], 1e-8)
    for k in controls:
        fields['real_minus_'+k] = fields['real'] - fields[k]

    models = {'public_base': b}
    fits = {}
    for k, values in fields.items():
        models[k], fits[k] = fit_weight(b, values, d)
    for k, values in fields.items():
        if k != 'real':
            models[k+'_at_real_weight'] = merge(b, values, fits['real']['weight'])
        models[k+'_diagnostic_eighth'] = merge(b, values, .125)

    result = {
        'values_sha256': digest(path), 'official_protocol_sha256': digest(HERE/'official-protocol.md'),
        'incumbent': {'public': .3727161009, 'prior_sha256': meta['prior_sha256']},
        'calibration': {'feeds': 2524, 'grid': GRID, 'rms_by_arm': rms, 'weights': fits}, 'waves': {},
    }
    judge = official_scorer()
    for name, keep in [('calibration', cal), ('early', (t > FIT_END) & (t <= TUNE_END)), ('late', t > TUNE_END)]:
        ff, ii, yy = (v[keep] for v in (f, i, y))
        scores = {k: assess(values[keep], ff, ii, yy, judge) for k, values in models.items()}
        scores.update({'raw_'+k: assess(values[keep].astype('f4'), ff, ii, yy, judge) for k, values in raw.items()})
        pairs = [(k, 'public_base') for k in models if k != 'public_base']
        pairs += [('raw_'+k, 'raw_base') for k in arms]
        for k in controls:
            pairs.extend([('real', k), ('real', k+'_at_real_weight'), ('raw_real', 'raw_'+k),
                          ('real_diagnostic_eighth', k+'_diagnostic_eighth')])
        count = len(scores['public_base']['ndcg'])
        ndcg = {k: v['summary']['ndcg'] for k, v in scores.items()}
        if name in EXPECTED:
            expected_count, expected_ndcg = EXPECTED[name]
            assert count == expected_count
            np.testing.assert_allclose(ndcg['public_base'], expected_ndcg, rtol=0, atol=1e-12)
        comparison = {f'{a}_vs_{b}': extended(scores[a], scores[b], yy, ff) for a, b in pairs}
        result['waves'][name] = {'feeds': count, 'full_ndcg': ndcg, 'comparisons': comparison}
    result['positive_on_both'] = {
        name: all(result['waves'][period]['comparisons'][name]['delta'] > 0 for period in EXPECTED)
        for name in ('real_vs_public_base', 'real_vs_matched', 'real_vs_matched_at_real_weight',
                     'real_minus_matched_vs_public_base', 'real_minus_matched_at_real_weight_vs_public_base')
    }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--values', type=Path, default=VALUES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-source', action='store_true')
    args = parser.parse_args()
    if args.audit_source:
        save(args.output or HERE/'source-support.json', source_support(args.values.parent))
    else:
        save(args.output or HERE/'official-results.json', evaluate(args.values))
