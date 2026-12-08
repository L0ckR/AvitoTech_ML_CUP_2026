"""Evaluate a competitor-specific calibrated logit change on the full official slates."""
import json

import numpy as np
import polars as pl

from .forward import HERE, WORK
from ...catalog_comparisons.missing_history_context.direct.evaluate import fit_readout, nearest_observed_choice, diagnostic
from ...production_budget_audit.evaluation.score import inputs, assess, compare, components, map_to_archive, official_scorer
from ...sequential_transducer.context_readout.fit import make_baseline

GRID = (0., .25, .5, 1.)


def features(difference, feed, category, density):
    gid = np.unique(np.stack((feed, category), axis=1), axis=0, return_inverse=True)[1]
    count = np.bincount(gid)
    mean = (np.bincount(gid, weights=difference)/count)[gid]
    within = difference-mean
    return np.column_stack((difference, within, within*np.log1p(density), mean*np.log1p(count[gid])))


def main():
    f, i, y, b, archive, waves = inputs()
    keys = pl.read_parquet(WORK/'val/keys.parquet')
    np.testing.assert_array_equal(keys['feed_id'], f)
    np.testing.assert_array_equal(keys['item_id'], i)
    _, _, fit, _ = make_baseline()
    read = lambda name: np.load(WORK/'val'/(name+'.npy'))
    cat, density = read('category'), read('density')
    val = {name:read(name).astype('f8') for name in ('native', 'near', 'within_a', 'within_b', 'global')}
    base = b.astype('f8')
    directions = {name:val[a]-val[z] for name, a, z in (
        ('specific','near','within_a'), ('sham','within_b','within_a'), ('broad','within_a','global'))}
    fitted, weights = {}, {}
    for k, diff in directions.items():
        fitted[k], weights[k] = fit_readout(features(diff, f, cat, density), base, y, f, fit)
    cal = waves['cal']
    def shifted(direction, multiplier):
        return (base+multiplier*direction).astype('f4')
    def judge_scores(v, m, judge=None):
        return assess(v[m], f[m], i[m], y[m], judge)
    calibration = {k:[float(judge_scores(shifted(fitted[k], a), cal)['ndcg'].mean()) for a in GRID] for k in fitted}
    select = {k:GRID[int(np.argmax(v))] for k,v in calibration.items()}
    (HERE/'frozen.json').write_text(json.dumps(dict(weights=weights, calibration=calibration, dose=select), indent=2)+'\n')
    scores = {'base':b, 'primary':shifted(fitted['specific'], select['specific']),
              'fitted_unshrunk':shifted(fitted['specific'], 1.),
              'equal_dose_sham':shifted(fitted['sham'], select['specific']),
              'matched_weights_sham':shifted(features(directions['sham'], f, cat, density) @ weights['specific']['weights'],select['specific']),
              'sham_selected':shifted(fitted['sham'], select['sham']),
              'broad':shifted(fitted['broad'], select['broad'])}
    for k, diff in {**directions, 'near_minus_native':val['near']-val['native'],
                    'rewired_minus_native':val['within_a']-val['native']}.items():
        mapped = map_to_archive((archive.astype('f8')+diff).astype('f4'), archive, f, i)
        scores[k+'_one_seed'] = shifted((mapped.astype('f8')-archive)/3, 1.)
    judge = official_scorer()
    result = {}
    for phase,m in waves.items():
        ff, yy, cc, bb = f[m], y[m], cat[m], b[m]
        computed = {k:judge_scores(v, m, judge) for k,v in scores.items()}
        start, n = components(ff)
        left, right = nearest_observed_choice(ff, cc, yy, bb, np.repeat(n>8, n))
        margins = {k:fitted[k][m][left]-fitted[k][m][right] for k in fitted}
        core = [v['ndcg'] for v in computed.values()]
        result[phase] = dict(feeds=len(n), rows=int(m.sum()), base=float(computed['base']['ndcg'].mean()),
             relative_to_base={k:compare(v, computed['base'], yy) for k,v in computed.items() if k!='base'},
             primary_vs_equal_sham=compare(computed['primary'], computed['equal_dose_sham'], yy),
             primary_vs_matched_weights=compare(computed['primary'], computed['matched_weights_sham'], yy),
             matched_choice=diagnostic(ff[left], np.ones(len(left), bool), margins),
             per_feed_oracle_all=float(np.mean(np.max(core, axis=0)-computed['base']['ndcg'])))
    (HERE/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(select, {p:{k:round(v['delta'],6) for k,v in w['relative_to_base'].items()} for p,w in result.items()})


if __name__ == '__main__':
    main()
