"""Cross-period evaluation of event composition conditional on exact donor occurrence counts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .. import evaluate as scoring
from ..population.build import atomic_json
from ..population.readout import DOSES, fit_panel
from ..seq_covisits import readout as pilot
from ...target_guided_updates.evaluate import compare

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-retrieved-history-ranker/event-counts')
MIN_ROWS = 32
PENALTY = .03


def inputs():
    receipt = json.loads((HERE/'build.json').read_text())
    if (receipt['donor_parts'], receipt['query_split'], receipt['query_parts'],
        receipt['query_feeds'], receipt['query_rows']) != (512, 'val', 64, 14423, 1389971):
        raise ValueError('Expected all validation feeds and the complete train donor source')
    data, _, counts, _, oof, fit, parent, sha = pilot.load(work=WORK, receipt_dir=HERE)
    if counts.shape != (1389971, 10) or counts.dtype != np.float32:
        raise ValueError('Expected ten raw float32 integers')
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError('Event counts are not nonnegative integers')
    return data, counts, oof, fit, parent, sha


def reference_at_count(counts, total, fit):
    """Fit the conditional means of log1p(type count) without labels."""
    size = total[fit]
    train = counts[fit]
    masses = train.sum(axis=0, dtype='f8')
    shares = masses / max(1., masses.sum())
    by_size = np.bincount(size)
    points = np.union1d([0], np.flatnonzero(by_size >= MIN_ROWS))
    offsets = np.zeros((len(points), counts.shape[1]))
    for j, share in enumerate(shares):
        residual = np.log1p(train[:, j].astype('f8')) - np.log1p(size * share)
        sums = np.bincount(size, weights=residual)
        offsets[:, j] = sums[points] / np.maximum(1, by_size[points])
    return dict(shares=shares.tolist(), knots=points.tolist(), corrections=offsets.tolist(),
                minimum_rows=MIN_ROWS)


def type_residuals(counts, total, reference):
    log_volume = np.log1p(total.astype('f8'))
    knots = np.log1p(np.asarray(reference['knots'], dtype='f8'))
    offsets = np.asarray(reference['corrections'])
    result = np.empty_like(counts, dtype='f4')
    for j, share in enumerate(reference['shares']):
        correction = np.interp(log_volume, knots, offsets[:, j])
        result[:, j] = (np.log1p(counts[:, j].astype('f8')) -
                        np.log1p(total * share) - correction)
    if np.any(result[total == 0] != 0):
        raise ValueError('Empty-count candidates must have zero composition residuals')
    return result


def center(raw, off):
    lengths = np.diff(off)
    means = np.add.reduceat(raw.astype('f8'), off[:-1], axis=0) / lengths[:, None]
    return raw - np.repeat(means, lengths, axis=0)


def learn_types(residual, fixed_logits, target, fit, off):
    selected_sizes = np.diff(off)[fit[off[:-1]]]
    start = np.r_[0, np.cumsum(selected_sizes)[:-1]]
    centered = center(residual, off)[fit]
    scale = np.sqrt((np.add.reduceat(centered**2, start, axis=0) /
                     selected_sizes[:, None]).mean(axis=0)).clip(.05)
    z = (centered / scale).astype('f4').astype('f8')
    fixed = fixed_logits[fit]
    y = target[fit].astype('f8')
    positive = np.add.reduceat(y, start)
    if np.any(positive == 0):
        raise ValueError('A training feed has no positive candidate')
    y = y / np.repeat(positive, selected_sizes)

    def objective(w):
        scores = fixed + z @ w
        scores -= np.repeat(np.maximum.reduceat(scores, start), selected_sizes)
        numer = np.exp(scores)
        denom = np.add.reduceat(numer, start)
        loss = (np.log(denom).sum() - y @ scores) / len(start)
        gradient = z.T @ (numer / np.repeat(denom, selected_sizes) - y) / len(start)
        return loss + PENALTY * .5 * (w @ w), gradient + PENALTY * w

    solved = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=120, gtol=1e-7))
    if not solved.success:
        raise RuntimeError(solved.message)
    return dict(coef=solved.x.tolist(), scale=scale.tolist(), loss=float(solved.fun),
                iterations=int(solved.nit), penalty=PENALTY)


def volume(counts):
    return counts.sum(axis=1, dtype=np.int64).astype(np.int32)


def intensity(total):
    return np.log1p(total.astype('f4'))[:, None]


def directions(counts, off, model):
    total = volume(counts)
    base = pilot.reconstruct(intensity(total), [0], model['frequency'], off)
    residual = type_residuals(counts, total, model['conditional_means'])
    typed = model['types']
    z = (center(residual, off) / np.array(typed['scale'])).astype('f4')
    return base, base + (z @ typed['coef']) / model['frequency']['coef'][0]


def fit_model(counts, data, oof, fit):
    off = data['off']
    total = volume(counts)
    base, freq_model = fit_panel(intensity(total), oof, data['y'], fit, off)
    temperature = freq_model['coef'][0]
    fixed = temperature * (scoring.standardized(oof, off) + base)
    reference = reference_at_count(counts, total, fit)
    residual = type_residuals(counts, total, reference)
    types = learn_types(residual, fixed, data['y'], fit, off)
    return dict(frequency=freq_model, conditional_means=reference, types=types)


def freeze():
    data, counts, oof, fit, parent, sha = inputs()
    off = data['off']
    model = fit_model(counts, data, oof, fit)
    signals = directions(counts, off, model)
    mask = np.repeat(data['cal'], np.diff(off))
    parent_z = scoring.standardized(parent, off)
    calibrated = {}
    for name, signal in zip(('frequency', 'frequency_and_types'), signals):
        curve = [float(pilot.measure(pilot.apply(parent_z, parent, signal, dose), data, mask)['ndcg'].mean())
                 for dose in DOSES]
        calibrated[name] = dict(dose=DOSES[int(np.argmax(curve))], cal_ndcg=curve)
    atomic_json(HERE/'frozen.json', dict(model=model, arms=calibrated, grid=DOSES,
        feature_sha256=sha, validation_sha256=scoring.DATA_SHA, parent_sha256=scoring.PARENT_SHA,
        fit_feeds=5006, cal_feeds=2524))


def evaluate():
    file = HERE/'frozen.json'
    frozen = json.loads(file.read_text())
    data, counts, _, _, parent, sha = inputs()
    if (sha, scoring.DATA_SHA, scoring.PARENT_SHA) != (
            frozen['feature_sha256'], frozen['validation_sha256'], frozen['parent_sha256']):
        raise ValueError('Inputs, baseline, labels or masks changed after freeze')
    off = data['off']
    zparent = scoring.standardized(parent, off)
    common, typed = directions(counts, off, frozen['model'])
    freq_dose = frozen['arms']['frequency']['dose']
    typed_dose = frozen['arms']['frequency_and_types']['dose']
    predictions = dict(frequency=pilot.apply(zparent, parent, common, freq_dose),
                       frequency_and_types=pilot.apply(zparent, parent, typed, typed_dose),
                       frequency_at_typed_dose=pilot.apply(zparent, parent, common, typed_dose))
    total = volume(counts)
    present = counts > 0
    judge = scoring.official_scorer()
    waves = {}
    coverage = {}
    for period in ('all', 'fit', 'cal', 'early', 'late'):
        feeds = np.ones(len(off)-1, dtype=bool) if period == 'all' else data[period]
        rows = np.repeat(feeds, np.diff(off))
        positive = rows & (data['y'] > 0)
        coverage[period] = dict(feeds=int(feeds.sum()), rows=int(rows.sum()), positives=int(positive.sum()),
            observed=int(np.count_nonzero(total[rows])), positive_observed=int(np.count_nonzero(total[positive])),
            multi_type=int(np.count_nonzero(present[rows].sum(axis=1) > 1)),
            per_type_rows=present[rows].sum(axis=0).tolist(), per_type_positives=present[positive].sum(axis=0).tolist())
        if period in ('all', 'fit'):
            continue
        base = pilot.measure(parent, data, rows, judge)
        scores = {k:pilot.measure(v, data, rows, judge) for k,v in predictions.items()}
        y = data['y'][rows]
        waves[period] = dict(parent_ndcg=float(base['ndcg'].mean()),
            arms={k:dict(ndcg=float(s['ndcg'].mean()), **compare(s,base,y)) for k,s in scores.items()},
            types_vs_frequency=compare(scores['frequency_and_types'],scores['frequency'],y),
            types_vs_frequency_at_equal_dose=compare(scores['frequency_and_types'],scores['frequency_at_typed_dose'],y))
        if period == 'cal':
            for name, arm in frozen['arms'].items():
                np.testing.assert_allclose(waves[period]['arms'][name]['ndcg'], max(arm['cal_ndcg']), atol=1e-12,rtol=0)
    report = dict(frozen_sha256=scoring.sha(file), parent_public=scoring.PUBLIC, coverage=coverage, waves=waves)
    atomic_json(HERE/'results.json',report)
    for k,w in waves.items():
        print(k,w['arms']['frequency_and_types']['delta'],w['arms']['frequency']['delta'],
              w['types_vs_frequency_at_equal_dose']['delta'],flush=True)


def smoke():
    # Constant composition and variable totals: no opportunity for type residuals to move scores.
    rng = np.random.default_rng(7364)
    nfeed, nitem = 55, 42
    off = np.arange(0,nfeed*nitem+1,nitem)
    size = len(off[:-1])*nitem
    total = rng.integers(0,5,size=size)
    y = np.zeros(size,'i4')
    baseline = rng.normal(size=size).astype('f4')
    choices = (baseline + rng.normal(size=size)).reshape(nfeed,nitem).argmax(1)
    y[off[:-1]+choices] = 1
    fit = np.arange(size)<45*nitem
    counts = np.zeros((size,10),'f4')
    counts[:,0] = total
    counts[:,1] = 2*total
    model = fit_model(counts, dict(off=off,y=y), baseline, fit)
    freq, typed = directions(counts,off,model)
    np.testing.assert_allclose(typed,freq,atol=1e-10,rtol=0)
    # Missing totals and unseen candidate type combinations use the locked training expectation.
    modified=counts.copy()
    modified[~fit,0]=0
    modified[~fit,9]=total[~fit]+100
    fixed_again=fit_model(modified,dict(off=off,y=y),baseline,fit)
    assert fixed_again==model
    # Within a single exact frequency, the known synthetic type effect must be recoverable.
    equal_counts = np.zeros_like(counts)
    first = rng.random(size) > .5
    equal_counts[first,0] = 3
    equal_counts[~first,1] = 3
    chosen = (baseline + 5*first + rng.normal(size=size)).reshape(nfeed,nitem).argmax(1)
    truth = np.zeros_like(y)
    truth[off[:-1]+chosen] = 1
    planted = fit_model(equal_counts,dict(off=off,y=truth),baseline,fit)
    only_volume, with_types = directions(equal_counts,off,planted)
    np.testing.assert_allclose(only_volume, 0., rtol=0, atol=1e-12)
    assert with_types[first & ~fit].mean() > with_types[~first & ~fit].mean()
    print('Smoke passed: equal-frequency recovery, constant composition and held-out invariance')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','evaluate','smoke'))
    stage=parser.parse_args().stage
    {'freeze':freeze,'evaluate':evaluate,'smoke':smoke}[stage]()
