"""Measure per-feed upside and downside of the proposed full two-seed replacement."""
import json
import numpy as np

from .data import val, WORK, HERE, FIT_END, TUNE_END
from .evaluate import map_to_archive, SEEDS
from ..choice_expert.evaluate import ranked_metrics, components, transfer, BINS


def main():
    z = val()
    official = json.loads((HERE / 'gain-results.json').read_text())
    bins = json.loads(BINS.read_text())['bins']
    scores = {s:np.load(WORK / f'gain-pred-{s}-real.npy') for s in SEEDS}
    result = {}
    for wave, mask in [('early', (z['tt'] > FIT_END) & (z['tt'] <= TUNE_END)), ('late', z['tt'] > TUNE_END)]:
        f,i,y,b = (z[k][mask] for k in ('feed','it','y','base'))
        new = b.astype(float).copy()
        for s in SEEDS:
            ref = z['archives'][s][mask]
            predicted = map_to_archive(scores[s][mask],ref,f,i)
            new += (predicted.astype(float) - ref) / 3
        old_nd = ranked_metrics(b,f,i,y)[0]
        new_nd = ranked_metrics(new.astype('f4'),f,i,y)[0]
        delta = new_nd - old_nd
        assert abs(delta.mean() - official[wave]['variants']['both_replace_real']['delta']) < 1e-12
        _,n = components(f)
        result[wave] = dict(
            observed=float(delta.mean()), perfect_keep_or_replace=float(np.maximum(delta,0).mean()),
            gross_harm=float(np.minimum(delta,0).mean()),
            public_length_adjusted_upside=transfer(np.maximum(delta,0),n,bins),
            matching_labels=int((abs(delta)<1e-12).sum()), feeds=len(delta),
            long_routed_gain=float((delta*(n>=120)).mean()),
            long_routed_perfect_keep_or_replace=float((np.maximum(delta,0)*(n>=120)).mean()))
    (HERE/'release-capacity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__ == '__main__':
    main()
