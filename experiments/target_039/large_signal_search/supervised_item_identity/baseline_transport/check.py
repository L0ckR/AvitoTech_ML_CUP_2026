"""Transport the earlier baseline procedure onto the same external candidates."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal
from ...choice_expert.evaluate import (
    FIT_END, KEYS, R02, SEEDS, TUNE_END, calibration, centered, components,
)
from ...cross_category_audience.evaluate import combine as fit_covisits
from ...exact_covisits.recent.release import HERE as COVISITS, apply, arrays
from ...organic_choices.evaluate import baselines
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import assess, digest, merge, official_scorer
from ..crossed_categories.official import combine as add_category

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-supervised-item-identity')
CHOICE = Path('/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet')
ALPHA = 1 / 32


def read(path):
    return json.loads(path.read_text())


def plain_anchor(raw, public_anchor, external, public_rank):
    keys = raw.filter(external).select(KEYS)
    f, i = [keys[k].to_numpy() for k in KEYS[:2]]
    scores, hashes = [], {}
    for seed in SEEDS:
        path = R02 / f'seed-{seed}/validation_predictions.parquet'
        pred = pl.read_parquet(path).sort(*KEYS[:2])
        assert pred.select(KEYS).cast(keys.schema).equals(keys)
        hashes[seed] = digest(path)
        scores.append(pred['score'].to_numpy().astype(float))
    logits = np.mean(scores, axis=0)
    ranks = ordinal(f, i, np.mean([ordinal(f, i, s) for s in scores], axis=0))
    st, n = components(f)
    values = logits[np.lexsort((logits, f))] + 1e-10 * (np.arange(len(f)) - np.repeat(st, n))
    out = public_anchor.copy()
    for order, use in ((public_rank[external], 'public'), (ranks, 'plain')):
        restored = np.empty(len(f), dtype=float)
        restored[np.lexsort((order, f))] = values
        np.testing.assert_array_equal(ordinal(f, i, restored), order)
        restored = centered(restored, st, n)
        if use == 'public':
            np.testing.assert_allclose(restored, public_anchor[external], rtol=0, atol=1e-13)
        else:
            out[external] = restored
    return out, ranks, hashes


def field(raw, subpath, receipt_dir):
    path = WORK / subpath / 'values-val.parquet'
    report = read(HERE.parent / receipt_dir / 'official-results.json')
    assert digest(path) == report.get('scores_sha256', report.get('score_file_sha256'))
    keys = raw.select(KEYS[:2])
    pred = pl.read_parquet(path, columns=[*KEYS[:2], 'personal'])
    assert pred.select(KEYS[:2]).cast(keys.schema).equals(keys)
    return pred['personal'].to_numpy().astype(float), report['calibration']['real_rms']


def metrics(ref, xcat, numeric, y, lengths):
    out = {}
    for name, sel in [('all', np.ones(len(lengths), bool)), ('5-50', (lengths>=5)&(lengths<=50)),
                      ('51-119', (lengths>=51)&(lengths<=119)), ('120+', lengths>=120)]:
        if not sel.any():
            continue
        result = dict(feeds=int(sel.sum()), base_ndcg=float(ref['ndcg'][sel].mean()))
        for kind, new in [('crossed_categories', xcat), ('stable_numeric', numeric)]:
            delta = (new['ndcg'] - ref['ndcg'])[sel]
            pos = y[new['top'][sel]]
            prev = y[ref['top'][sel]]
            result[kind] = dict(delta=float(delta.mean()), n_fixed=int((pos>prev).sum()),
                                n_lost=int((pos<prev).sum()), ndcg=float(new['ndcg'][sel].mean()))
        out[name] = result
    return out


def report():
    d, provenance = inputs()
    raw, fit, anchor, bases, choice_receipt = baselines()
    f,i,y,t,u = [raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp','user_id')]
    for key, val in (('f',f), ('i',i), ('y',y), ('t',t)):
        np.testing.assert_array_equal(val, d[key])
    st, size = components(f)
    ext = t > FIT_END
    order_public = bases['public_predecessor']
    plain, plain_rank, hashes = plain_anchor(raw, anchor, ext, order_public)
    cat, cat_scale = field(raw, 'crossed-categories', 'crossed_categories')
    cat = centered(cat, st, size)
    num, num_scale = field(raw, 'crossed-context/stability', 'crossed_context/stability')
    pred = pl.read_parquet(CHOICE).sort(*KEYS[:2])
    assert pred.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    p, q = [pred[k].to_numpy() for k in ('direct','intrinsic')]
    keys, old, new = arrays('val')
    assert keys.cast(raw.select(KEYS[:2]).schema).equals(raw.select(KEYS[:2]))
    tc = np.sort(t[st][fit[st]])[fit[st].sum()*2//3]
    prior = fit & (t>=tc)
    adapt = fit & (t<tc) & ~np.isin(u,u[prior & (u>0)])
    np.testing.assert_array_equal(prior, d['prior'])
    assert adapt[st].sum() == 5006 and prior[st].sum() == 2524
    inc,w = calibration(anchor,p-q,y,f,adapt,st,size)
    protected,cv = fit_covisits(inc.astype(float),[old,new],y,adapt,f)
    np.testing.assert_array_equal(protected[prior],d['b'][prior])
    deployed_choice = choice_receipt['weights']['personal_vs_intrinsic']
    deployed_covisit = read(COVISITS/'submission.json')['calibration']
    weights = {'protected_5006':(w,cv), 'deployed_7533':(deployed_choice,deployed_covisit)}
    waves = {'prior':prior, 'early':ext & (t<=TUNE_END), 'late':t>TUNE_END}
    result = dict(alpha=ALPHA, scales=dict(crossed_categories=cat_scale,stable_numeric=num_scale),
                  scores_sha256=hashes, input_sha256=provenance['prior_sha256'], waves={}, coefficients=weights)
    judge = official_scorer()
    for anchor_name, order in [('plain', plain),('public',anchor)]:
        for train, (choice_w, cov_w) in weights.items():
            # Replay native subtraction precision of each historical artifact.
            diff = p-q if train=='protected_5006' else p.astype(float)-q.astype(float)
            choice = (choice_w['base']*order +
                      choice_w['expert']*centered(diff.astype(float),st,size)/choice_w['scale']).astype('f4')
            base = apply(choice,old,new,f,cov_w)
            if train == 'protected_5006':
                np.testing.assert_array_equal(base[prior],d['b'][prior])
            if train == 'deployed_7533' and anchor_name == 'public':
                np.testing.assert_array_equal(choice, bases['choice_release'])
                np.testing.assert_array_equal(base[ext],d['b'][ext])
            for wave,mask in waves.items():
                if wave == 'prior' and (anchor_name,train)!=('plain','protected_5006'):
                    continue
                ff,ii,yy,bb = [a[mask] for a in (f,i,y,base)]
                _,nn = components(ff)
                scores = [bb, add_category(ff,bb,cat[mask],cat_scale,ALPHA), merge(bb,num[mask]/num_scale,ALPHA)]
                rated = [assess(s,ff,ii,yy,judge) for s in scores]
                result['waves'].setdefault(wave,{})[anchor_name+'__'+train] = metrics(*rated,yy,nn)
    a=order_public[ext]
    b=plain_rank
    fe=f[ext]
    stx,nx=components(fe)
    different=(a!=b)
    result['anchor_changes']={}
    for wave,m in [('early',t[ext][stx]<=TUNE_END),('late',t[ext][stx]>TUNE_END)]:
        result['anchor_changes'][wave]={}
        for tag,mask in [('all',m), ('5-50',m&(nx<=50)&(nx>=5)),('51-119',m&(nx>=51)&(nx<=119)),('120+',m&(nx>=120))]:
            row=np.repeat(mask,nx)
            result['anchor_changes'][wave][tag]=dict(feeds=int(mask.sum()),
                    changed_feeds=int(np.logical_or.reduceat(different,stx)[mask].sum()),
                    changed_first=int(((a==np.repeat(nx,nx)) & different & row).sum()),
                    changed_row_fraction=float(different[row].mean()))
    ref = result['waves']['prior']['plain__protected_5006']
    bins = ('5-50','51-119','120+')
    weights_by_length = [ref[k]['feeds']/ref['all']['feeds'] for k in bins]
    result['plain_5006_standardized_to_prior_lengths'] = {
        wave: {model: float(sum(weight*scenarios['plain__protected_5006'][key][model]['delta']
                                for key,weight in zip(bins,weights_by_length)))
               for model in ('crossed_categories','stable_numeric')}
        for wave,scenarios in result['waves'].items()}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for w,scenarios in result['waves'].items():
        for scenario, rows in scenarios.items():
            print(w,scenario,[(k,round(r['base_ndcg'],6),round(r['crossed_categories']['delta'],7),
                               round(r['stable_numeric']['delta'],7)) for k,r in rows.items()])


if __name__ == '__main__':
    report()
