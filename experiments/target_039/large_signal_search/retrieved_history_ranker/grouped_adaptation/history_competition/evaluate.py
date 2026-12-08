"""Test fixed residuals against the issued temporal FT200 and two matched controls."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ... import evaluate as ev, seed_pool
from ...weight_average import after_fullft, forecast
from .stage import WORK

HERE = Path(__file__).resolve().parent
RIDGE = .10
AMOUNT = .25
SEED = 20261121


def transform(context, offset, fit):
    size = np.diff(offset)
    # Column processing keeps the 1.4M-row transform small and reproducible.
    x = np.empty_like(context, dtype='f4')
    for j in range(x.shape[1]):
        v = context[:, j].astype('f8')
        m = np.add.reduceat(v, offset[:-1]) / size
        v -= np.repeat(m, size)
        sd = np.sqrt(np.mean(v[fit]**2))
        x[:, j] = (v / max(sd, 1e-9)).clip(-5., 5.)
    return x


def novelty(x, fit, names):
    v = x[fit].astype('f8')
    v -= v.mean(axis=0)
    old, new = v[:, :34], v[:, 34:]
    coef = np.linalg.lstsq(old.T @ old, old.T @ new, rcond=1e-9)[0]
    residual = new - old @ coef
    fraction = np.sum(residual**2, axis=0) / np.maximum(np.sum(new**2, axis=0), 1e-15)
    return dict(zip(names[34:], map(float, fraction)))


def shuffled_indices(offset):
    rng = np.random.Generator(np.random.PCG64(SEED))
    p = np.empty(offset[-1], dtype='i4')
    for lo, hi in zip(offset[:-1], offset[1:]):
        p[lo:hi] = lo + rng.permutation(hi-lo)
    return p


def predictions(x, perm, z, y, offset, fit_feeds, arm):
    if arm == 'existing':
        features = x[:, :34]
    elif arm == 'real':
        features = x
    elif arm == 'shuffled':
        features = np.column_stack((x[:, :34], x[perm, 34:]))
    else:
        raise ValueError(arm)
    fit_rows = np.repeat(fit_feeds, np.diff(offset))
    size = np.diff(offset)[fit_feeds]
    off = np.r_[0, size.cumsum()]
    fx = features[fit_rows]
    sy, score = y[fit_rows], z[fit_rows]
    p = np.exp(score-np.repeat(np.maximum.reduceat(score, off[:-1]), size))
    p /= np.repeat(np.add.reduceat(p, off[:-1]), size)
    pos = np.add.reduceat(sy, off[:-1])
    if np.any(pos==0):
        raise ValueError('Expected click-positive fitting feeds')
    target = sy / np.repeat(pos, size)
    gradient = np.zeros(fx.shape[1])
    hessian = np.zeros((len(gradient), len(gradient)))
    for start in range(0, len(size), 128):
        end = min(start+128, len(size))
        lo, hi = off[start], off[end]
        v = fx[lo:hi].astype('f8')
        weighted = p[lo:hi, None]*v
        mean = np.add.reduceat(weighted, off[start:end]-lo, axis=0)
        hessian += v.T @ weighted - mean.T @ mean
        gradient += v.T @ (target[lo:hi]-p[lo:hi])
    coef = np.linalg.solve(hessian/len(size) + RIDGE*np.eye(len(gradient)), gradient/len(size))
    return features @ coef.astype('f4'), coef


def pair(new, ref, y):
    d = new['ndcg'] - ref['ndcg']
    margin = 1.96*d.std(ddof=1)/np.sqrt(len(d))
    result = ev.compare(new, ref, y)
    return {k:result[k] for k in ('delta','top1_helped','top1_hurt','top1_changed','feeds_helped','feeds_hurt')} | {
        'paired_normal_ci95':[float(d.mean()-margin),float(d.mean()+margin)]}


def main():
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    ev.validate_groups(d)
    keys, off = seed_pool.canonical('val')
    np.testing.assert_array_equal(keys['feed_id'], d['f'])
    np.testing.assert_array_equal(keys['item_id'], d['i'])
    sizes = np.diff(off)
    fit_feeds = d['fit'] | d['cal']
    fit_rows = np.repeat(fit_feeds, sizes)
    assert fit_feeds.sum()==7530 and len(keys)==1389971
    clocks=d['t'][off[:-1]]
    assert clocks[fit_feeds].max()<clocks[d['early']|d['late']].min()
    source_path=forecast.forecast_path('val', 200)
    source_sha=json.loads((HERE.parent/'temporal-stage-200.json').read_text())['source_sha']
    cols=after_fullft.read_forecasts(source_path, keys, source_sha)
    source=.5*(ev.standardized(cols['last42'],off)+ev.standardized(cols['last666'],off))
    z=ev.standardized(source,off)
    arr = np.load(WORK / 'context.npy', mmap_mode='r')
    names=(WORK/'names.txt').read_text().splitlines()
    assert arr.shape==(len(keys),44) and len(names)==44 and len(set(names))==44
    x=transform(arr,off,fit_rows)
    fraction=novelty(x,fit_rows,names)
    print('Fraction unexplained on early data', fraction, flush=True)
    if max(fraction.values()) <= .10:
        raise ValueError('None of the new columns shows independent variation')
    perm=shuffled_indices(off)
    score, coef = {}, {}
    for arm in ('existing','real','shuffled'):
        score[arm], w=predictions(x,perm,z,d['y'],off,fit_feeds,arm)
        coef[arm]=list(map(float,w))
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/'submission.json').read_text()))
    issued,ext,rows,receipt=after_fullft.fullft_external(keys,d,parent)
    outer_sizes=sizes[ext]
    zft=ev.standardized(issued,np.r_[0,outer_sizes.cumsum()])
    combo={k:(zft+AMOUNT*v[rows]).astype('f4') for k,v in score.items()}
    judge=ev.official_scorer()
    evaluations={}
    for name in ('early','late'):
        m=np.repeat(d[name][ext],outer_sizes)
        f,i,y=(d[k][rows][m] for k in ('f','i','y'))
        arm_scores=dict(ft200=issued[m])|{k:v[m] for k,v in combo.items()}
        r={k:ev.assess(v,f,i,y,judge) for k,v in arm_scores.items()}
        np.testing.assert_allclose(r['ft200']['summary']['ndcg'],receipt['waves'][name]['candidate'],rtol=0,atol=2e-13)
        comparisons={f'{k}_vs_ft200':pair(r[k],r['ft200'],y) for k in combo}
        for k in ('existing','shuffled'):
            comparisons[f'real_vs_{k}']=pair(r['real'],r[k],y)
        evaluations[name]=dict(feeds=int(d[name].sum()),candidates=len(f),
                               ndcg={k:v['summary']['ndcg'] for k,v in r.items()},comparisons=comparisons)
        print(name, evaluations[name],flush=True)
    keep=all(a['comparisons']['real_vs_'+k]['delta']>0 for a in evaluations.values()
             for k in ('ft200','existing','shuffled'))
    out=dict(protocol_sha256=ev.sha(HERE/'protocol.md'),data_sha256=ev.DATA_SHA,source_graph_sha256=source_sha,
             issued_ft200_sha256=after_fullft.ISSUED_FT,external_ft200_sources=receipt['inputs'],
             feature_matrix_sha256=ev.sha(WORK/'context.npy'),
             candidate_order_sha256=hashlib.sha256(keys.to_numpy().astype('<i4').tobytes()).hexdigest(),fit_feeds=int(fit_feeds.sum()),fit_candidates=int(fit_rows.sum()),
             seed=SEED,residual_weight=AMOUNT,ridge=RIDGE,feature_order=names,coefficients=coef,
             unexplained_variance_fraction=fraction,waves=evaluations,passes=bool(keep))
    ev.write_report(HERE/'results.json',out)


if __name__=='__main__':
    main()
