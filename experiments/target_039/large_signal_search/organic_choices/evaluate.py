"""Independent frozen evaluation of organic next-action matching on the full official slates."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert.evaluate import (
    BINS, FIT_END, KEYS, TUNE_END, calibration, centered, components, diagnostics,
    official_scorer, prepare, ranked_metrics, transfer,
)
from ..choice_expert.release.second import HERE as RELEASE, WORK as CHOICE
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-organic-hard-choice')
SOURCE=('real','shuffled','raw')


def baselines():
    raw,fit,rank,anchor=prepare()
    assert not raw.select('feed_id','item_id').is_duplicated().any()
    feed=raw['feed_id'].to_numpy();time=raw['timestamp'].to_numpy();user=raw['user_id'].to_numpy()
    assert len(raw)==1389971 and raw['feed_id'].n_unique()==14423
    assert np.unique(feed[fit]).size==7533 and not np.intersect1d(user[fit&(user>0)],user[(time>FIT_END)&(user>0)]).size
    starts,sizes=components(feed)
    path=CHOICE/'validation-predictions-equal-42-666.parquet'
    receipt=json.loads((RELEASE/'equal-42-666.json').read_text())
    assert digest(path)==receipt['input_sha256']
    choice=pl.read_parquet(path)
    assert choice.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    weight=receipt['weights']['personal_vs_intrinsic']
    difference=choice['direct'].to_numpy().astype(float)-choice['intrinsic'].to_numpy().astype(float)
    strong=(weight['base']*anchor+weight['expert']*centered(difference,starts,sizes)/weight['scale']).astype('f4')
    assert np.isfinite(strong).all()
    scores={'public_predecessor':rank, 'choice_release':strong}
    return raw,fit,anchor,scores,receipt


def read_verified(path,raw):
    frame=pl.read_parquet(path)
    assert set(frame.columns)==set(KEYS+list(SOURCE))
    # The normal exporter stores one complete candidate list for every official key. Accept arbitrary row order.
    frame=frame.sort('feed_id','item_id')
    assert len(frame)==len(raw) and frame.null_count().to_numpy().sum()==0
    assert frame.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    out={k:frame[k].to_numpy().astype('f8') for k in SOURCE}
    assert all(np.isfinite(s).all() for s in out.values())
    return out


def evaluate(path,only_bases=False):
    raw,fit,anchor,scores,receipt=baselines()
    y,f,item,t=[raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp')]
    starts,sizes=components(f)
    weights={}
    if not only_bases:
        signals=read_verified(path,raw)
        for src,values in signals.items():
            scores[src]=values
        for tag,anc in [('public_predecessor',anchor),('choice_release',scores['choice_release'].astype(float))]:
            for src in SOURCE:
                k=tag+'_plus_'+src
                scores[k],weights[k]=calibration(anc,signals[src],y,f,fit,starts,sizes)
    bins=json.loads(BINS.read_text())['bins']
    assert sum(k['public'] for k in bins)==8580 and abs(sum(k['public_weight'] for k in bins)-1)<1e-12
    judge=official_scorer()
    results={}
    for wave,sel in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)]:
        yy,ff,ii=y[sel],f[sel],item[sel]
        st,ns=components(ff)
        assert len(ns)=={'early':2069,'late':4811,'pooled':6880}[wave]
        nd,top={},{}
        if wave!='pooled': frame=pl.DataFrame({'feed_id':ff,'target':yy})
        for name,value in scores.items():
            s=value[sel]
            nd[name],top[name]=ranked_metrics(s,ff,ii,yy)
            if wave!='pooled':
                official=judge(frame.with_columns(pl.Series('score',s.astype('f4'))))
                assert official['groups']==len(ns) and official['independent_numpy_check']=='passed'
                np.testing.assert_allclose(official['ndcg'],nd[name].mean(),atol=1e-12,rtol=0)
        # Cross-check both baselines against the archived / previous official replay.
        for name,tag in [('choice_release','add_personal_vs_intrinsic'),('public_predecessor','incumbent')]:
            exp=receipt['waves'][wave]['metrics'][tag]['ndcg']
            np.testing.assert_allclose(nd[name].mean(),exp,rtol=0,atol=1e-12)
        def contrast(a,b):
            diff=nd[a]-nd[b]
            return dict(delta_ndcg=float(diff.mean()),delta_ndcg_public_length_mix=transfer(diff,ns,bins),
                        top1_fixed=int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                        top1_lost=int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum()),
                        top1_item_changed=int((ii[top[a]]!=ii[top[b]]).sum()),
                        feeds_improved=int((diff>1e-12).sum()),feeds_worsened=int((diff< -1e-12).sum()))
        compare={}
        diag={}
        if not only_bases:
            for a,b in [('real','shuffled'),('real','raw')]:
                compare[a+'_minus_'+b]=contrast(a,b)
            for tag in ('choice_release','public_predecessor'):
                for b in ('baseline','shuffled','raw'):
                    comp=tag if b=='baseline' else tag+'_plus_'+b
                    compare[tag+'_real_minus_'+b]=contrast(tag+'_plus_real',comp)
            inside=scores['public_predecessor'][sel]>np.repeat(ns,ns)-10
            for k in ['public_predecessor','choice_release',*SOURCE]:diag[k]=diagnostics(scores[k][sel],inside,st,ns,yy)
        results[wave]=dict(feeds=len(ns),candidates=len(ff),positives=int(yy.sum()),metrics={k:{'ndcg':float(z.mean()),
                 'ndcg_public_length_mix':transfer(z,ns,bins),'top1_positives':int(yy[top[k]].sum())} for k,z in nd.items()},
                 comparisons=compare,top10_pair_choice=diag)
    summary=dict(fit_feeds=int(len(np.unique(f[fit]))),fit_rows=int(fit.sum()),source_public_result=.3715796696,
                 baseline_choice_receipt_sha256=digest(RELEASE/'equal-42-666.json'),weights=weights,waves=results,
                 evaluator_sha256=digest(HERE/'evaluate.py'),evaluation_protocol_sha256=digest(HERE/'evaluation-protocol.md'),
                 public_length_weights_sha256=digest(BINS))
    if only_bases:
        print({w:{k:v['ndcg'] for k,v in x['metrics'].items()} for w,x in results.items()});return
    summary['input_sha256']=digest(path)
    summary['training']=json.loads((HERE/'training.json').read_text())
    (HERE/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({w:{k:round(v['delta_ndcg'],6) for k,v in x['comparisons'].items()} for w,x in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only-bases',action='store_true');p.add_argument('--input',type=Path,default=WORK/'predictions.parquet')
    a=p.parse_args();evaluate(a.input,a.only_bases)
