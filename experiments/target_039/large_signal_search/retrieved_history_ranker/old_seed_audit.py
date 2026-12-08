"""Pool all three old r02 seeds, before and after their target adaptation."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import evaluate as ev
from .seed_pool import member_values, resolve_rank_ties

OUT = Path(__file__).with_name('old-seeds.json')
BASE = Path('/tmp/avito-fulltrain/results/train-r02')
SEEDS = (42, 666, 2026)
PRE = {42:('/tmp/avito-cross-seed-latents-039/seed42-keys.parquet','raw'),
       666:('/tmp/avito-observation-neural-039/validation.parquet','raw'),
       2026:('/tmp/avito-cross-source-stack/r02-pretrained-2026-val.parquet','score')}


def inputs(keys, target, which):
    frames, provenance = {}, {}
    for seed in SEEDS:
        folder = BASE / f'seed-{seed}'
        plan = json.loads((folder/'run.json').read_text())
        assert plan['pretraining']['feeds'] == 3151208 and len(set(plan['pretraining']['parts'])) == 512
        path, col = PRE[seed] if which == 'pretrained' else (folder/'validation_predictions.parquet','score')
        data = pl.read_parquet(path).select(*ev.KEY, 'target', pl.col(col).alias('score')).sort(ev.KEY)
        if len(data) != len(keys):
            if which != 'pretrained' or len(data) != 1_389_971:
                raise ValueError(path)
            data = data.join(keys, on=ev.KEY,how='semi').sort(ev.KEY)
        assert data.select(ev.KEY).equals(keys) and np.array_equal(target, data['target'].to_numpy())
        values = data['score'].to_numpy()
        assert values.dtype == np.float32 and np.isfinite(values).all()
        frames[seed] = values
        provenance[seed] = dict(input=str(path), file_sha256=ev.sha(path),
                                checkpoint=ev.sha(folder / ('pretrained.pt' if which=='pretrained' else 'model.pt')),
                                selected_epoch=None if which=='pretrained' else plan['selected_epoch'])
        if which=='pretrained':
            receipt=json.loads((Path(__file__).resolve().parent.parent/'cross_source_stack'/'strong.json').read_text())
            source=receipt['r02'][str(seed)]
            assert source['checkpoint_sha256']==provenance[seed]['checkpoint'] and source['scores_sha256']==provenance[seed]['file_sha256']
    return frames, provenance


def analyze_wave(keys, y, raw, judge):
    f,i = (keys[c].to_numpy() for c in ev.KEY)
    off=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1,len(f)]
    get=lambda v:ev.assess(v,f,i,y,judge)['ndcg']
    baseline={s:get(raw[s]) for s in SEEDS}
    per_feed_z={s:member_values(raw[s],f,off,'z') for s in SEEDS}
    per_feed_rank={s:member_values(raw[s],f,off,'rank') for s in SEEDS}
    result=dict(single={s:float(v.mean()) for s,v in baseline.items()},
                mean_within_feed_score_corr={})
    for a,b in combinations(SEEDS,2):
        z1,z2=per_feed_z[a],per_feed_z[b]
        active=(np.add.reduceat(z1*z1,off[:-1])>0)&(np.add.reduceat(z2*z2,off[:-1])>0)
        corr=(np.add.reduceat(z1*z2,off[:-1])/np.diff(off))[active]
        result['mean_within_feed_score_corr'][f'{a}+{b}']=float(corr.mean())
    for mode,data in [('z',per_feed_z),('rank',per_feed_rank),('rank_unresolved',per_feed_rank)]:
        per_size={}
        for n in [2,3]:
            trials={}
            deltas=[]
            for cohort in combinations(SEEDS,n):
                total=sum(data[s] for s in cohort)
                pred=(resolve_rank_ties(total, sum(per_feed_z[s] for s in cohort), f)
                      if mode=='rank' else (total/n).astype('f4'))
                score=get(pred)
                delta=score-np.mean([baseline[s] for s in cohort],axis=0)
                trials['+'.join(map(str,cohort))]=dict(ndcg=float(score.mean()),
                     delta_to_mean_members=float(delta.mean()), feeds_helped=int((delta>1e-12).sum()),
                     feeds_hurt=int((delta< -1e-12).sum()))
                deltas.append(delta)
            per_size[n]=dict(subsets=trials,mean_ndcg=float(np.mean([t['ndcg'] for t in trials.values()])),
                             mean_gain_vs_same_single_members=float(np.mean(deltas)))
        result[mode]=per_size
    return result


def main():
    if ev.sha(ev.DATA)!=ev.DATA_SHA:raise ValueError("Unknown evaluation manifest")
    with np.load(ev.DATA) as d:
        ev.validate_groups(d)
        mask=np.repeat(d['early']|d['late'],np.diff(d['off']))
        early=np.repeat(d['early'],np.diff(d['off']))[mask]
        keys=pl.DataFrame({'feed_id':d['f'][mask],'item_id':d['i'][mask]})
        labels=d['y'][mask]
    out={}
    judge=ev.official_scorer()
    for which in ('pretrained','adapted'):
        raw, provenance=inputs(keys,labels,which)
        out[which]=dict(inputs=provenance)
        for label,region in [('early',early),('late',~early)]:
            out[which][label]=analyze_wave(keys.filter(region),labels[region],
                                           {s:x[region] for s,x in raw.items()},judge)
    ev.write_report(OUT,out)
    print(OUT,flush=True)
    for stage,rows in out.items():
        print(stage,[(w,rows[w]['single'],[(n,rows[w]['z'][n]['mean_ndcg']) for n in [2,3]]) for w in ('early','late')],flush=True)


if __name__=='__main__':
    main()
