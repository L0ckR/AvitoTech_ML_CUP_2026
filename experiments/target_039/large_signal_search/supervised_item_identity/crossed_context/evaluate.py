"""Estimate transfer on protected slates, compare real and shuffled scores, and package test predictions."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from ..evaluate import GRID, KEYS, choose_pairs, fit_weight, witness_flags
from ...exact_covisits.recent.release import HERE as PUBLIC_DIR, OUT as INCUMBENT
from ...implicit_action_als.supervised_coverage.measure import counts
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import (
    FIT_END, TUNE_END, RAW, assess, compare, components, digest, merge, official_scorer,
)

HERE = Path(__file__).resolve().parent
ROOT = Path('/tmp/avito-supervised-item-identity')
WORK = ROOT/'crossed-context'
TEMPLATE = Path('/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet')
CROSS = Path('/tmp/avito-sequential-transducer/context-readout/cross-calibrated-base.npz')
COMPARISONS = (
    ('real', 'base'), ('sham', 'base'), ('sham_fixed', 'base'),
    ('real', 'sham'), ('real', 'sham_fixed'), ('raw_real', 'raw_sham'),
    ('ordinary', 'base'), ('ordinary_fixed', 'base'), ('real', 'ordinary'), ('real', 'ordinary_fixed'),
    ('raw_real', 'raw_ordinary'),
)


def load_scores(path, keys):
    frame = pl.read_parquet(path, columns=[*KEYS, 'personal', 'sham', 'ordinary', 'n'])
    assert len(frame) == len(keys) and not frame.null_count().to_numpy().any()
    assert frame.select(KEYS).cast(keys.schema).equals(keys) and not keys.is_duplicated().any()
    n = frame['n'].to_numpy()
    assert n.dtype.kind in 'iu' and (n >= 0).all()
    values = {k: frame[k].to_numpy().astype('f8') for k in ('personal', 'sham', 'ordinary')}
    for field in values.values():
        assert np.isfinite(field).all() and (field[n == 0] == 0).all()
    return values, n


def tune(base, f, y, mask, values, n):
    scale = float(np.sqrt(np.square(values['personal'][mask & (n > 0)]).mean()))
    assert np.isfinite(scale)
    result, models = {'base': base}, {}
    for name, source in [('real', 'personal'), ('sham', 'sham'), ('ordinary', 'ordinary')]:
        z = values[source] / max(scale, 1e-8)
        result[name], models[name] = fit_weight(base, z, dict(f=f, y=y, prior=mask))
    for control in ('sham', 'ordinary'):
        result[control+'_fixed'] = merge(base, values[control]/max(scale, 1e-8), models['real']['weight'])
    for scores in result.values():
        np.testing.assert_array_equal(scores[n == 0], base[n == 0])
    return result, dict(real_rms=scale, models=models, supported_rows=int((mask & (n > 0)).sum()))


def secondary(d, meta, values, n, primary):
    """Reconstruct scales only from a protected earlier period, without touching the two evaluation waves."""
    with np.load(CROSS) as z:
        assert z['prior_hash'].item() == meta['prior_sha256']
        expected = HERE.parents[1]/'target_guided_updates/train.py'
        assert z['upstream'].item() == digest(expected)
        base, old = z['baseline'], z['train_mask']
    assert np.array_equal(base[~old], d['b'][~old])
    s, sizes = components(d['f'])
    assert old[s].sum() == 5006 and np.array_equal(np.repeat(old[s], sizes), old)
    cal = d['prior']
    assert not (old & cal).any() and d['t'][old].max() < d['t'][cal].min()
    _, older = tune(base, d['f'], d['y'], old, values, n)
    answer = {'protected_archive_sha256': digest(CROSS), 'fit_5006': older}
    judge = official_scorer()
    for period, sel in [('older_5006', old), ('main_2524', cal)]:
        local = {name:d[name][sel] for name in ['f','i','y']}
        f, i, y = (local[k] for k in ('f','i','y'))
        anchor = base[sel]
        b = assess(anchor, f, i, y, judge)
        row = {'base': float(b['ndcg'].mean()), 'cross_applications': {}}
        for where, fit in [('older', older), ('main', primary)]:
            outcome = {}
            for name, key in [('real','personal'),('sham','sham'),('ordinary','ordinary')]:
                pred = merge(anchor, values[key][sel]/max(fit['real_rms'], 1e-8), fit['models'][name]['weight'])
                item = assess(pred, f, i, y, judge)
                outcome[name] = compare(item, b, y)['delta']
            row['cross_applications'][where] = outcome
        answer[period] = row
    return answer


def pair_stats(rows, scores, f, i, y, cat, state, *, same_category=True, comparisons=COMPARISONS):
    p, q, gap = rows.T
    assert (gap <= 3).all() and np.all(f[p] == f[q]) and len(np.unique(f[p])) == len(p)
    assert np.all(y[p] == 1) and np.all(y[q] == 0)
    assert np.all((cat[p] == cat[q]) == same_category) and np.all(state[p] == state[q])
    signs = {name: np.sign(v[p].astype('f8')-v[q].astype('f8')) for name,v in scores.items()}
    stats = {name: dict(correct=int((z > 0).sum()), wrong=int((z < 0).sum()), ties=int((z == 0).sum()),
                        accuracy=float(((z > 0) + .5*(z == 0)).mean()) if len(z) else None)
             for name,z in signs.items()}
    changes = {}
    for model, ref in comparisons:
        actual, original = signs[model], signs[ref]
        transitions = np.zeros((3,3), dtype='i8')
        np.add.at(transitions, ((original+1).astype(int), (actual+1).astype(int)), 1)
        changes[model+'_vs_'+ref] = dict(wrong_to_correct=int(transitions[0,2]),
            correct_to_wrong=int(transitions[2,0]), counts_from_to_wrong_tie_correct=transitions.tolist())
    h = hashlib.sha256(np.column_stack((f[p],i[p],i[q])).astype('<i8').tobytes()).hexdigest()
    return dict(feeds=len(rows), keys_sha256=h, gap123=np.bincount(gap,minlength=4)[1:].tolist(),
                covisit_states=np.bincount(state[p],minlength=4).tolist(), scores=stats, comparisons=changes)


def audit_raw_scores(split, path, weights_path):
    """Recompute every score in sampled full raw slates with independent numeric ranking."""
    from scipy.stats import rankdata

    data = pl.scan_parquet(path)
    feeds = data.select(pl.col('feed_id').unique().sort()).collect()['feed_id'].to_numpy()
    chosen = np.random.default_rng(928400).choice(feeds, size=48, replace=False)
    folder = RAW if split == 'val' else TEMPLATE.parent/'impressions'
    raw = (pl.scan_parquet(str(folder/'*.parquet')).select(*KEYS, *[f'f{j}' for j in range(1, 6)])
           .filter(pl.col('feed_id').is_in(chosen.tolist())).collect())
    assert len(raw) == len(chosen)
    reference = {k: np.load(WORK/('ref-'+k+'.npy'), mmap_mode='r') for k in ('ids','mean','n')}
    with np.load(weights_path) as z:
        names = ('personal','sham','ordinary')
        betas = np.stack([z[name] for name in names], axis=1).astype('f8')
    frames = []
    for feed, ids, *fields in raw.iter_rows():
        ids = np.asarray(ids)
        ix = np.searchsorted(reference['ids'], ids)
        assert np.array_equal(reference['ids'][ix], ids)
        x = np.asarray(fields, dtype='f8').T
        r = rankdata(x, axis=0, method='average')/len(ids)
        feat = np.column_stack((x, x*x, x==0., r, r*r, x*r, r*(len(ids)<=50), r*(len(ids)>=120)))
        n = reference['n'][ix]
        score = ((feat-reference['mean'][ix])@betas) * (n/(n+5.))[:,None]
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(feed,len(n)), item_id=ids,n=n,
                                       **{key:score[:,j] for j,key in enumerate(names)})))
    check = pl.concat(frames).sort(KEYS)
    actual = data.filter(pl.col('feed_id').is_in(chosen.tolist())).collect().sort(KEYS)
    assert check.select([*KEYS,'n']).cast(actual.select([*KEYS,'n']).schema).equals(actual.select([*KEYS,'n']))
    errors = {}
    for name in names:
        expected, found = check[name].to_numpy(), actual[name].to_numpy()
        np.testing.assert_allclose(expected, found, atol=2e-7, rtol=1e-6)
        errors[name] = float(np.max(np.abs(expected-found)))
    return dict(feeds=len(chosen), rows=len(check), max_abs_error=errors,
                weights_sha256=digest(weights_path), reference_sha256=digest(WORK/'reference.json'))


def scale_audit(weights_path):
    from .fields import features
    from ...sequential_transducer.data import Shard, parts

    with np.load(weights_path) as z:
        beta = z['personal'].astype('f8')
    source = {}
    for tag in ('train','all','nearby','same_order'):
        with np.load(WORK/(tag+'.npz')) as z:
            differences = z['diff'].astype('f8').sum(1)
        source[tag] = dict(rows=len(differences), nonzero_columns=(np.abs(differences)>1e-6).sum(0).tolist(),
                           rms_columns=np.sqrt(np.square(differences).mean(0)).tolist(),
                           margin_rms=float(np.sqrt(np.square(differences@beta).mean())))
    ids, ref, observed = [np.load(WORK/(key+'.npy'),mmap_mode='r') for key in ('ref-ids','ref-mean','ref-n')]
    contributors = np.zeros(len(beta))
    square_sum = 0.
    row_count = 0
    for part in parts('val'):
        slate = Shard('val', part)
        sizes = np.repeat(slate.size, slate.size)
        x = features(slate.x, slate.rank2.astype('f4')/(2*sizes[:,None]), sizes)
        ix = np.searchsorted(ids,slate.iid)
        n = observed[ix]
        keep = n > 0
        terms = ((x[keep]-ref[ix[keep]]) * beta) * (n[keep]/(n[keep]+5.))[:,None]
        score = terms.sum(1)
        contributors += terms.T@score
        square_sum += score@score
        row_count += len(score)
    np.testing.assert_allclose(contributors.sum(),square_sum,rtol=1e-12)
    share = contributors/square_sum
    return dict(source=source, coefficients=beta.tolist(), supported_val_rows=row_count,
                val_score_rms=float(np.sqrt(square_sum/row_count)), mean_square_fraction_by_column=share.tolist(),
                raw_f3_and_squared_f3_fraction=float(share[[2,7]].sum()),
                all_f3_transformations_fraction=float(share[np.arange(2,len(beta),5)].sum()))


def save(path, obj):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def evaluate(path, output):
    d, meta = inputs()
    f, i, y, t, b, cal = (d[k] for k in ('f','i','y','t','b','prior'))
    keys = pl.DataFrame(dict(feed_id=f,item_id=i))
    graph, old, recent = witness_flags('val')
    assert graph.cast(keys.schema).equals(keys)
    state = old.astype('i4') + 2*recent.astype('i4')
    raw = (pl.scan_parquet(str(RAW/'*.parquet')).select(*KEYS,'target','category_id')
           .explode('item_id','target','category_id').sort(KEYS).collect())
    assert raw.select(KEYS).cast(keys.schema).equals(keys) and np.array_equal(raw['target'], y)
    cat = raw['category_id'].to_numpy()
    npos = counts(i, np.load(ROOT/'all_positive_item.npy'), np.load(ROOT/'all_positive_degree.npy'))
    values, n = load_scores(path, keys)
    models, calibration = tune(b, f, y, cal, values, n)
    diagnostic = secondary(d, meta, values, n, calibration)
    for name, v in (('real', 'personal'), ('sham', 'sham'), ('ordinary', 'ordinary')):
        m = calibration['models'][name]
        expected=max(m['ndcg_grid'])-diagnostic['main_2524']['base']
        np.testing.assert_allclose(diagnostic['main_2524']['cross_applications']['main'][name],
                                   expected, rtol=0, atol=1e-12)
    models.update(raw_real=values['personal'], raw_sham=values['sham'], raw_ordinary=values['ordinary'])
    result = dict(score_file_sha256=digest(path), checked_rows=len(f), grid=GRID, calibration=calibration,
                  protected_base_sha256=meta['prior_sha256'], judge_sha256=meta['judge_sha256'],
                  descriptive_calibration=diagnostic, waves={})
    judge = official_scorer()
    for wave, mask in [('early',(t>FIT_END)&(t<=TUNE_END)), ('late',t>TUNE_END)]:
        ff,ii,yy,cc,gg,nn,pp = (v[mask] for v in (f,i,y,cat,state,n,npos))
        scores = {k:v[mask] for k,v in models.items()}
        stats = {k:assess(v,ff,ii,yy,judge) for k,v in scores.items()}
        np.testing.assert_allclose(stats['base']['ndcg'].mean(), {
            'early': .3836177174603258, 'late': .3829634213681394}[wave], rtol=0, atol=1e-12)
        groups = choose_pairs(ff,ii,yy,scores['base'],cc,gg,nn)
        pairs = {'all':groups['all'], 'both_previously_shown':groups['both_previously_positive'],
                 'both_previously_positive':choose_pairs(ff,ii,yy,scores['base'],cc,gg,pp)['both_previously_positive']}
        previous = json.loads((HERE.parent/'results.json').read_text())['waves'][wave]['matched']
        summaries = {k:pair_stats(r,scores,ff,ii,yy,cc,gg) for k,r in pairs.items()}
        for k in ('all','both_previously_positive'):
            assert previous[k]['selected_keys_sha256'] == summaries[k]['keys_sha256']
        _, sizes = components(ff)
        assert len(sizes) == {'early':2069,'late':4811}[wave]
        row = dict(feeds=len(sizes), rows=len(ff), positives=int(yy.sum()), supported_rows=int((nn>0).sum()),
                   supported_positives=int(yy[nn>0].sum()), ndcg={k:float(v['ndcg'].mean()) for k,v in stats.items()},
                   contrasts={a+'_vs_'+r:compare(stats[a],stats[r],yy) for a,r in COMPARISONS},
                   matched=summaries)
        result['waves'][wave] = row
        print(wave, {ref:row['contrasts']['real_vs_'+ref]['delta'] for ref in ('base','sham','sham_fixed','ordinary','ordinary_fixed')}, flush=True)
    if path.parent.resolve() in (WORK.resolve(), (WORK/'stability').resolve()):
        weights_path = path.parent/'weights.npz'
        result['raw_replay'] = audit_raw_scores('val', path, weights_path)
        result['score_scale_diagnostic'] = scale_audit(weights_path)
    save(output,result)
    return result


def assemble(base, field, n, weight, rms, template, output):
    anchor = base['score'].to_numpy()
    result = merge(anchor, field/max(rms, 1e-8), weight)
    np.testing.assert_array_equal(result[n == 0], anchor[n == 0])
    expected = pl.read_parquet(template)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp=Path(folder)/'submission.parquet'
        write_submission(base.select(KEYS).with_columns(pl.Series('score',result)),template,tmp)
        back=pl.read_parquet(tmp)
        assert back.schema==expected.schema and back.select(KEYS).equals(expected.select(KEYS))
        np.testing.assert_array_equal(back.sort(KEYS)['score'].to_numpy(),result)
        tmp.replace(output)
    return dict(rows=len(result), feeds=base['feed_id'].n_unique(), supported_rows=int((n>0).sum()),
                changed_scores=int(np.count_nonzero(result!=anchor)), sha256=digest(output))


def release(variant):
    directory = HERE/variant
    data = WORK/variant
    report_path = directory/'official-results.json'
    report = json.loads(report_path.read_text())
    assert report['score_file_sha256'] == digest(data/'values-val.parquet')
    incumbent_receipt = json.loads((PUBLIC_DIR/'public-result.json').read_text())
    assert digest(INCUMBENT) == incumbent_receipt['local_sha256']
    base = pl.read_parquet(INCUMBENT).sort(KEYS)
    test = data/'values-test.parquet'
    values, n = load_scores(test, base.select(KEYS))
    test_replay = audit_raw_scores('test', test, data/'weights.npz')
    for k in ('weights_sha256', 'reference_sha256'):
        assert report['raw_replay'][k] == test_replay[k]
    calibration = report['calibration']
    alpha = calibration['models']['real']['weight']
    tag = '-'+variant if variant else ''
    output = directory/f'submission-crossed-context{tag}.parquet'
    receipt = assemble(base, values['personal'], n, alpha, calibration['real_rms'], TEMPLATE, output)
    receipt.update(weight=alpha, rms=calibration['real_rms'], template_sha256=digest(TEMPLATE), test_replay=test_replay,
                   reference_sha256=incumbent_receipt['local_sha256'], reference_public=incumbent_receipt['public_ndcg'],
                   evaluation_sha256=digest(report_path), test_prediction_sha256=digest(test), submitted=False)
    save(output.with_suffix('.json'), receipt)
    print(receipt, flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--release', action='store_true')
    cli.add_argument('--scores', type=Path)
    cli.add_argument('--variant', choices=('initial','stability'), default='initial')
    cli.add_argument('--output', type=Path)
    args=cli.parse_args()
    variant = '' if args.variant=='initial' else args.variant
    if args.release:
        release(variant)
    else:
        evaluate(args.scores or WORK/variant/'values-val.parquet', args.output or HERE/variant/'official-results.json')
