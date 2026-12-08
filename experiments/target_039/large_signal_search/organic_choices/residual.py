"""Secondary diagnostic on the learned term in the matcher's additive architecture."""
import json

import numpy as np
import polars as pl

from .evaluate import HERE, WORK, baselines, read_verified
from ..choice_expert.evaluate import BINS, FIT_END, TUNE_END, calibration, components, official_scorer, ranked_metrics, transfer


def main():
    raw, fit, anchor, base, _ = baselines()
    signals = read_verified(WORK / 'predictions.parquet', raw)
    y, f, item, timestamp = [raw[k].to_numpy() for k in ('target', 'feed_id', 'item_id', 'timestamp')]
    starts, sizes = components(f)
    bins = json.loads(BINS.read_text())['bins']
    judge = official_scorer()
    summary = {}
    for name, base_for_fit in [('public_predecessor', anchor), ('choice_release', base['choice_release'].astype(float))]:
        scores = {'base': base[name]}
        weights = {}
        for arm in ('real', 'shuffled'):
            scores[arm], weights[arm] = calibration(
                base_for_fit, signals[arm] - signals['raw'], y, f, fit, starts, sizes)
        entry = {'weights': weights}
        for wave, mask in [('early', (timestamp > FIT_END) & (timestamp <= TUNE_END)), ('late', timestamp > TUNE_END)]:
            ndcg = {}
            _, n = components(f[mask])
            for arm, s in scores.items():
                ndcg[arm], _ = ranked_metrics(s[mask], f[mask], item[mask], y[mask])
                verify = judge(pl.DataFrame({'feed_id': f[mask], 'target': y[mask], 'score': s[mask].astype('f4')}))
                np.testing.assert_allclose(ndcg[arm].mean(), verify['ndcg'], rtol=0, atol=1e-12)
            entry[wave] = {'ndcg': {k: float(v.mean()) for k, v in ndcg.items()}}
            for comp in ('base', 'shuffled'):
                diff = ndcg['real'] - ndcg[comp]
                entry[wave]['real_minus_'+comp] = dict(delta=float(diff.mean()), public_mix=transfer(diff, n, bins))
        summary[name] = entry
    (HERE / 'residual-diagnostic.json').write_text(json.dumps(summary, indent=2)+'\n')
    print({k: {w: v[w]['real_minus_base']['delta'] for w in ('early', 'late')} for k, v in summary.items()})


if __name__ == '__main__':
    main()
