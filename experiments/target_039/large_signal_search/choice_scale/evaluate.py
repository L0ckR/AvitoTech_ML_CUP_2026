"""Official-slate, time-separated comparison of new training slates with repeated old slates."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert import evaluate as original
from ..choice_expert.release import second as previous

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-choice-scale')
SEEDS = (42, 666)
PREDS = ('direct', 'intrinsic')
PUBLIC = 'public_predecessor'
KEYS = ['feed_id', 'item_id']


def expert(path, expected, archived=False):
    before = original.digest(path)
    frame = pl.read_parquet(path).sort(KEYS)
    expected_cols = set(expected.columns) | set(PREDS) | ({'donor'} if archived else set())
    assert set(frame.columns) == expected_cols
    assert frame.select(expected.columns).cast(expected.schema).equals(expected)
    assert all(frame[k].dtype == pl.Float32 and frame[k].null_count() == 0 and frame[k].is_finite().all() for k in PREDS)
    assert original.digest(path) == before
    return {k: frame[k].to_numpy().astype(np.float64) for k in PREDS}, before


def personal(tables):
    # Same float64 operation order as the published two-seed release.
    return (np.mean([x['direct'] for x in tables], axis=0) -
            np.mean([x['intrinsic'] for x in tables], axis=0))


def seed_path(family, seed, split='val'):
    if family == 'original':
        return previous.WORK / ('validation-predictions.parquet' if seed == 42 else 'validation-predictions-666.parquet')
    return WORK / f'{family}-{seed}-{split}.parquet'


def original_report(name):
    path = {'42': original.HERE/'results.json', '666': previous.HERE/'seed-666.json',
            'equal': previous.HERE/'equal-42-666.json'}[name]
    return json.loads(path.read_text())


def evaluate(seeds=SEEDS, baseline_only=False):
    seeds = tuple(seeds)
    raw, fit, incumbent, anchor = original.prepare()
    expected = raw.select(original.KEYS)
    f,i,y,t,u = [raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp','user_id')]
    st, sz = original.components(f)
    assert len(raw)==1389971 and len(st)==14423 and not raw.select(KEYS).is_duplicated().any()
    assert np.unique(f[fit]).size==7533 and fit.sum()==726714
    assert not np.intersect1d(u[fit & (u>0)],u[(t>original.FIT_END)&(u>0)]).size
    families = ('original',) if baseline_only else ('original','repeat','new')
    scores, weights, hashes = {PUBLIC:incumbent}, {}, {}
    for family in families:
        tables = {}
        for seed in seeds:
            path = seed_path(family,seed)
            tables[str(seed)], hashes[f'{family}-{seed}'] = expert(path,expected,archived=family=='original')
            if family=='original':
                assert hashes[f'{family}-{seed}']==original_report(str(seed))['input_sha256']
        sets = {k:[v] for k,v in tables.items()}
        if len(seeds)==2:
            sets['equal'] = list(tables.values())
        for name,group in sets.items():
            arm=family+'-'+name
            scores[arm], weights[arm] = original.calibration(anchor,personal(group),y,f,fit,st,sz)
            if family=='original':
                old = original_report(name)['weights']['personal_vs_intrinsic']
                np.testing.assert_allclose([weights[arm][k] for k in old], list(old.values()), rtol=2e-8,atol=2e-9)
        del tables,sets,group
    bins=json.loads(original.BINS.read_text())['bins'];judge=original.official_scorer();waves={}
    for wave,sel in [('early',(t>original.FIT_END)&(t<=original.TUNE_END)),('late',t>original.TUNE_END),('pooled',t>original.FIT_END)]:
        yy, ff, ii = y[sel], f[sel], i[sel]; _, lengths=original.components(ff)
        assert len(lengths)=={'early':2069,'late':4811,'pooled':6880}[wave]
        nd,top={},{}
        frame=pl.DataFrame({'feed_id':ff,'target':yy})
        for arm,score in scores.items():
            nd[arm],top[arm]=original.ranked_metrics(score[sel],ff,ii,yy)
            if wave!='pooled':
                checked=judge(frame.with_columns(pl.Series('score',score[sel].astype('f4'))))
                assert checked['groups']==len(lengths) and checked['independent_numpy_check']=='passed'
                np.testing.assert_allclose(checked['ndcg'],nd[arm].mean(),rtol=0,atol=1e-12)
            if arm.startswith('original-') or arm==PUBLIC:
                name=arm.split('-')[-1] if arm!=PUBLIC else str(seeds[0]);archive=original_report(name)
                key=previous.ARM if arm!=PUBLIC else 'incumbent'
                np.testing.assert_allclose(nd[arm].mean(),archive['waves'][wave]['metrics'][key]['ndcg'],rtol=0,atol=1e-12)
        def contrast(a,b):
            delta=nd[a]-nd[b]
            return dict(delta_ndcg=float(delta.mean()), public_length_mix_delta=original.transfer(delta,lengths,bins),
                        top1_fixed=int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),top1_lost=int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum()),
                        top1_changes=int((ii[top[a]]!=ii[top[b]]).sum()), feeds_improved=int((delta>1e-12).sum()),feeds_worsened=int((delta< -1e-12).sum()))
        comparisons={}
        for name in [str(s) for s in seeds]+(['equal'] if len(seeds)==2 else []):
            for family in families:
                if family=='original':continue
                for compare in ([PUBLIC,'original-'+name,'repeat-'+name] if family=='new' else [PUBLIC,'original-'+name]):
                    arm=family+'-'+name;comparisons[arm+'_vs_'+compare]=contrast(arm,compare)
        waves[wave]=dict(n_feeds=len(lengths),candidates=len(sel.nonzero()[0]),ndcg={a:float(x.mean()) for a,x in nd.items()},comparisons=comparisons)
    report=dict(fit_feeds=7533,fit_rows=726714,weights=weights,input_sha256=hashes,protocol_sha256=original.digest(HERE/'protocol.md'),
                evaluate_sha256=original.digest(HERE/'evaluate.py'),calibration_and_metrics_sha256=original.digest(Path(original.__file__)),waves=waves)
    if baseline_only:
        print({k:v['ndcg'] for k,v in waves.items()},flush=True);return report
    sample_path=HERE/'sample.json';train_rows=json.loads(sample_path.read_text())['fit']
    report['training']={'source_sample_sha256':original.digest(sample_path),'matched_examples_per_arm':train_rows,'arms':{}}
    for seed in seeds:
        original_checkpoint=previous.WORK/f'expert-{seed}.pt'
        for family in ('new','repeat'):
            path=HERE/f'train-{family}-{seed}.json';r=json.loads(path.read_text())
            assert r['seed']==seed and r['arm']==family and r['rows']==train_rows and r['updates']==(train_rows+511)//512
            assert r['distinct_feeds']==(train_rows if family=='new' else 667555)
            assert r['latest_training_timestamp']<1789689600
            report['training']['arms'][f'{family}-{seed}']={**r,'receipt_sha256':original.digest(path),'checkpoint_sha256':original.digest(WORK/f'{family}-{seed}.pt'),'parent_sha256':original.digest(original_checkpoint)}
    if len(seeds)==2:
        report['release_supported']=all(waves[w]['comparisons']['new-equal_vs_'+c+'-equal']['delta_ndcg']>0
                                       for w in ('early','late') for c in ('original','repeat'))
    dest=HERE/('validation.json' if len(seeds)==2 else f'validation-{seeds[0]}.json')
    dest.write_text(json.dumps(report,indent=2)+'\n');print({w:x['ndcg'] for w,x in waves.items()},flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--baseline-only',action='store_true');parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args();evaluate((args.seed,) if args.seed else SEEDS,args.baseline_only)
