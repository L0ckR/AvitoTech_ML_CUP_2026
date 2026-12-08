"""Fit slate-level policies on exact discount changes at observed pair crossings."""
import json
from pathlib import Path
import numpy as np
import polars as pl

from ...cross_source_stack.library import CHOICE, WORK as STACK, keyed
from ...exact_covisits.recent.evaluate import arrays
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer
from .path import maximum, path, smoothed_choice

HERE = Path(__file__).resolve().parent
NAMES = ('witness_count', 'period_contrast', 'personal_choice', 'tree_vs_r02')


def percentiles(feed, values, sizes):
    order = np.lexsort((values, feed))
    sorted_feed, sorted_values = feed[order], values[order]
    n = len(values)
    edges = np.r_[0, np.flatnonzero((sorted_feed[1:] != sorted_feed[:-1]) |
                                    (sorted_values[1:] != sorted_values[:-1]))+1, n]
    offset = np.repeat(np.r_[0, np.cumsum(sizes[:-1])], sizes)
    rank = np.empty(n, 'f8')
    rank[order] = (np.repeat((edges[:-1]+edges[1:])/2, np.diff(edges))-offset) / np.repeat(sizes,sizes)
    return rank


def source_arrays(feed, size):
    keys, old, recent = arrays("val")
    np.testing.assert_array_equal(keys['feed_id'], feed)
    personal = keyed(CHOICE/'validation-predictions-equal-42-666.parquet', keys, ['direct','intrinsic'])
    models = keyed(STACK/'strong-val.parquet',keys,['catboost_source','r02_source'])
    first, second = old.astype(float), recent.astype(float)
    directions = [first+second, second-first, personal[:,0].astype(float)-personal[:,1],
                  percentiles(feed, models[:,0], size)-percentiles(feed, models[:,1], size)]
    return keys['item_id'].to_numpy(), directions


def stage():
    data, b, train_rows, prior = make_baseline()
    f,i,y,t = [data[k] for k in ('f','i','y','t')]
    st, size = components(f)
    fit = train_rows[st]
    cal = data['prior'][st]
    early, late = (t[st] > FIT_END) & (t[st] <= TUNE_END), t[st] > TUNE_END
    assert [a.sum() for a in (fit,cal,early,late)] == [5006,2524,2069,4811]
    item, directions = source_arrays(f, size)
    np.testing.assert_array_equal(i, item)
    def center(x):
        return x - np.repeat(np.add.reduceat(x,st)/size, size)
    def energy(x):
        return np.add.reduceat(x*x,st)/size
    core = center(b.astype(float))
    base_var = energy(core)
    design, contexts, scales = [], [], []
    for x in directions:
        x = center(x)
        var = energy(x)
        scale = np.sqrt(base_var[fit].mean()/var[fit].mean())
        cov = np.add.reduceat(x*core,st)/size
        denom = np.sqrt(var*base_var)
        corr = np.divide(cov,denom,out=np.zeros_like(cov),where=denom>1e-12)
        cut = float(np.median(corr[fit]))
        design.append(scale*x)
        contexts.append(corr > cut)
        scales.append({'factor':float(scale),'cut':cut})
    # A single fixed permutation preserves shared structure of the four input directions.
    perm = np.arange(len(f))
    rng = np.random.default_rng(5072)
    for s,n in zip(st,size):
        local = s + np.lexsort((i[s:s+n],-b[s:s+n]))
        for lo in range(0,n,8):
            block=local[lo:lo+8]
            perm[block]=rng.permutation(block)
    assert np.array_equal(np.sort(perm),np.arange(len(f))) and np.array_equal(f[perm],f)
    indices = np.flatnonzero(fit)
    fold = np.zeros(len(st),'i1')
    # Coarse chronological intervals never split a timestamp across folds.
    edges = np.quantile(t[st][fit], [.2,.4,.6,.8], method='lower')
    fold[indices] = np.searchsorted(edges, t[st][fit], side='left')
    return dict(f=f, i=i, y=y, b=b, st=st, n=size, fit=fit, cal=cal, early=early, late=late,
                fold=fold, x=design, null=[x[perm] for x in design], contexts=contexts, scales=scales,
                prior_hash=prior.get('prior_sha256'))


def fit_policy(d, null, contextual):
    b = d['b'].astype(float).copy()
    start, size = d['st'],d['n']
    roster = np.flatnonzero(d['fit'])
    info = []
    for k,x in enumerate(d['null'] if null else d['x']):
        region = d['contexts'][k].astype('i1') if contextual else np.zeros(len(start),'i1')
        row_weight = np.zeros(len(start))
        step = []
        for g in np.unique(region[roster]):
            ids = roster[region[roster]==g]
            loc,delta,times = [],[],[]
            for h in ids:
                row = slice(start[h],start[h]+size[h])
                curve=path(b[row], x[row], d['i'][row],d['y'][row])
                if len(curve.locations):
                    loc.append(curve.locations)
                    delta.append(curve.changes)
                    times.append(np.full(len(curve.locations), d['fold'][h], 'i1'))
            times = np.concatenate(times)
            points,changes = np.concatenate(loc),np.concatenate(delta)
            weights = []
            for h in range(5):
                include=times!=h
                weights.append(smoothed_choice(points[include],changes[include],sum(d['fold'][ids]!=h)))
            weight = float(np.median(weights))
            step.append(dict(group=int(g),feeds=len(ids),events=len(points),fold_weights=weights,weight=weight))
            row_weight[region==g]=weight
        info.append(step)
        b += np.repeat(row_weight,size)*x
    return b-d['b'],info


def evaluate():
    d = stage()
    y,f,i,b = [d[k] for k in ('y','f','i','b')]
    judge = official_scorer()
    masks={tag:np.repeat(d[tag],d['n']) for tag in ('cal','early','late')}
    row=masks['cal']
    models,coeffs,curves={},{},{}
    for arm,null,conditional in [('global',False,False),('context',False,True),
                                 ('global_sham',True,False),('context_sham',True,True)]:
        models[arm],coeffs[arm] = fit_policy(d,null,conditional)
        curves[arm]={}
        for dose in (0.,.25,.5,1.):
            score=(b[row].astype(float)+dose*models[arm][row]).astype('f4')
            curves[arm][dose]=float(assess(score,f[row],i[row],y[row])['ndcg'].mean())
        print(arm,coeffs[arm],curves[arm],flush=True)
    choice=max(((name,w) for name in ['global','context'] for w in (0.,.25,.5,1.)),
               key=lambda key:curves[key[0]][key[1]])
    primary, dose=choice
    sham=primary+'_sham'
    null_best=max(((name,w) for name in ['global_sham','context_sham'] for w in (0.,.25,.5,1.)),
                  key=lambda key:curves[key[0]][key[1]])
    frozen=dict(primary=primary, dose=dose, sham_selection=null_best, weights=coeffs,
                calibration=curves,coordinate_names=NAMES,scales=d['scales'],prior_hash=d['prior_hash'])
    (HERE/'frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
    results={}
    for tag in ('early','late'):
        row=masks[tag]
        ref=assess(b[row],f[row],i[row],y[row],judge)
        estimates={'public':ref}
        variants={'selected':choice,'matched_sham':(sham,dose),'selected_sham':null_best,
                  'global_full':('global',1.),'context_full':('context',1.),
                  'global_half':('global',.5),'context_half':('context',.5)}
        for label,(arm,w) in variants.items():
            score=(b[row].astype(float)+w*models[arm][row]).astype('f4')
            estimates[label]=assess(score,f[row],i[row],y[row],judge)
        ceilings={}
        ids=np.flatnonzero(d[tag])
        for name,src in zip(NAMES,d['x']):
            optimum=[]
            for h in ids:
                sl=slice(d['st'][h],d['st'][h]+d['n'][h])
                optimum.append(maximum(path(b[sl].astype(float),src[sl],i[sl],y[sl])))
            # Explicitly include the unmodified submitted score and its tie policy.
            ceilings[name]=float(np.maximum(optimum,ref['ndcg']).mean()-ref['ndcg'].mean())
        results[tag]=dict(feeds=len(ids),base=ref['summary']['ndcg'],
                          to_public={k:compare(v,ref,y[row]) for k,v in estimates.items() if k!='public'},
                          chosen_to_matched_sham=compare(estimates['selected'],estimates['matched_sham'],y[row]),
                          best_possible_single_direction_independent_weight_per_feed=ceilings)
        print(tag,results[tag]['to_public']['selected'],ceilings,flush=True)
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    evaluate()
