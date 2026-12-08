"""Evaluate actual score swaps only in competitor pairs decided without using a target."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from .fixed import CACHE, HERE, inputs, assess
from ....production_budget_audit.evaluation.score import official_scorer, compare

SOURCE=Path('/tmp/avito-sequence-choice-pilot')
GRID=[0.,.125,.25,.5,1.]


def changed_scores(b, x, p, weight):
    a,c=p.T
    margin=(b[a].astype('f8')-b[c])-weight*(x[c]-x[a])
    swap=(margin<0)&(b[a]>b[c])
    result=b.copy()
    left,right=a[swap],c[swap]
    result[left]=b[right];result[right]=b[left]
    return result,int(swap.sum())


def main(arm=None):
    f,i,y,b,_,waves=inputs()
    z=np.load(CACHE)
    k=pl.read_parquet(SOURCE/'val-keys.parquet')
    np.testing.assert_array_equal(k['feed_id'],f)
    np.testing.assert_array_equal(k['item_id'],i)
    np.testing.assert_array_equal(z['feed'],f)
    np.testing.assert_array_equal(z['item'],i)
    model_dir=SOURCE if arm is None else Path('/tmp/avito-sequence-choice-scale')/arm
    raw={k:np.load(model_dir/('val-'+k+'.npy')).astype('f8') for k in ('real','sham','item')}
    assert all(x.shape==b.shape and np.isfinite(x).all() for x in raw.values())
    dx={k:raw[k]-raw['item'] for k in ('real','sham')}
    out={};weights={}
    judge=official_scorer()
    for mode in ('cosine','furthest_rank'):
        p=z[mode]
        m=waves['cal']
        def subsets(mask):
            rr=np.full(len(f),-1,'i8')
            rr[mask]=np.arange(int(mask.sum()))
            return rr[p[mask[p[:,0]]]]
        cp=subsets(m)
        calibration={k:[float(assess(changed_scores(b[m],x[m],cp,a)[0],f[m],i[m],y[m])['ndcg'].mean()) for a in GRID] for k,x in dx.items()}
        dose={k:GRID[int(np.argmax(v))] for k,v in calibration.items()}
        weights[mode]=dict(cal=calibration,weights=dose)
        out[mode]={}
        for phase,m in waves.items():
            pp=subsets(m)
            def metrics(score):
                return assess(score,f[m],i[m],y[m],judge)
            inc=metrics(b[m])
            results={}
            for label,w in [('calibrated',dose['real']),('fixed',1.)]:
                scored={k:changed_scores(b[m],x[m],pp,w) for k,x in dx.items()}
                v={k:metrics(a[0]) for k,a in scored.items()}
                results[label]=dict(weight=w,swaps=scored['real'][1],to_base=compare(v['real'],inc,y[m]),
                                    sham_to_base=compare(v['sham'],inc,y[m]),to_sham=compare(v['real'],v['sham'],y[m]))
            out[mode][phase]=results
    filename='learned.json' if arm is None else 'learned-'+arm+'.json'
    (HERE/filename).write_text(json.dumps(dict(weights=weights,waves=out),indent=2)+'\n')
    print({mode:{p:v['calibrated']['to_base']['delta'] for p,v in phase.items()} for mode,phase in out.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['wide_full','wide_equal','strict_repeated'])
    main(parser.parse_args().arm)
