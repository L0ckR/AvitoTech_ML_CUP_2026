"""Learn one set of residuals on early choices, then freeze the dose before both external waves."""
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from . import features as ft
from ..retrieved_history_ranker import evaluate as ev
from ..retrieved_history_ranker.transfer_audit import chronological
from ..retrieved_history_ranker.weight_average.category_blend import input as parents


GRID = (0.,.25,.5,1.,2.)
ARMS = {'mean':('location','reliability'), 'real':('location','reliability','shape','normalizer'),
        'rotated':('location','reliability','rotated_shape','normalizer')}


def columns(arm):
    return [ft.COLS.index(f'{name}_{period}') for period in ft.PERIODS for name in ARMS[arm]]


def starts(feed):
    return np.r_[0,np.flatnonzero(feed[1:]!=feed[:-1])+1,len(feed)]


def fitted(x,parent,y,off):
    st=off[:-1]; size=np.diff(off)
    multiplicity=np.add.reduceat(y,st)
    if not (multiplicity>0).all():
        raise ValueError('Unlabelled fit menu')
    target=y / np.repeat(multiplicity,size)
    scale=np.maximum(.05,np.std(x,axis=0,dtype='f8'))
    z=np.clip(x/scale,-8,8)
    # The unknown temperature of the archived score is a nuisance parameter only at fit.
    ref=ev.standardized(parent,off)
    def objective(theta):
        score=theta[0]*ref+z@theta[1:]
        top=np.maximum.reduceat(score,st)
        exp=np.exp(score-np.repeat(top,size))
        norm=np.add.reduceat(exp,st)
        loss=top+np.log(norm)-np.add.reduceat(target*score,st)
        g=exp/np.repeat(norm,size)-target
        grad=np.r_[g@ref,g@z]/len(st)
        return loss.mean()+.01*(theta[1:]@theta[1:]), grad+np.r_[0.,.02*theta[1:]]
    theta=np.zeros(z.shape[1]+1);theta[0]=1.
    result=minimize(objective,theta,method='L-BFGS-B',jac=True,bounds=[(.15,4.)]+[(None,None)]*z.shape[1],options={'maxiter':150,'ftol':1e-12})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'Fit convergence failed: {result.message}')
    return dict(scale=scale.tolist(),temperature=result.x[0],coefs=result.x[1:].tolist(),loss=result.fun,
                updates=result.nit)


def correction(x,arm,model):
    v=np.clip(x[:,columns(arm)]/np.asarray(model['scale']),-8,8)
    return (v@np.asarray(model['coefs']))/model['temperature']


def apply(base,off,delta,weight):
    if weight==0:
        return base
    return (ev.standardized(base,off)+delta*weight).astype('f4')


def score(base,delta,w,d):
    return ev.assess(apply(base,d['off'],delta,w),d['f'],d['i'],d['y'],ev.official_scorer())


def basis_fit(x,d):
    with np.load(chronological.SCORES) as z:
        if ev.sha(chronological.SCORES)!=json.loads(chronological.SURROGATE.read_text())['array_file_sha256']:
            raise ValueError('Early surrogate changed')
        fit=z['row_fold']>=0; idx=z['rows'][fit]; f=z['feed_id'][fit]; i=z['item_id'][fit]
        ref=z['prior'][fit]
    np.testing.assert_array_equal(f,d['f'][idx]); np.testing.assert_array_equal(i,d['i'][idx]);off=starts(f)
    np.testing.assert_array_equal(idx,np.flatnonzero(np.repeat(d['fit'],np.diff(d['off']))))
    if len(off)!=3770:
        raise ValueError('Unexpected fit data')
    y=d['y'][idx].astype('f8');xx=x[idx]
    models={arm:fitted(xx[:,columns(arm)],ref,y,off) for arm in ARMS}
    ev.write_report(ft.HERE/'fit.json',dict(models=models,feeds=len(off)-1,rows=len(y),protocol_sha=ev.sha(ft.HERE/'protocol.md'),
                                            feature_sha=ev.sha(ft.WORK/'val.parquet'),evaluator_sha=ev.sha(Path(__file__))))
    return models


def release(name,models,weight):
    x=ft.transform('test');d,base,_,swa,_=parents.load_test()
    initial={'public':base,'swa512':swa}[name]
    scores=apply(initial,d['off'],correction(x,'real',models['real']),weight)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite test scores')
    sample=pl.read_parquet(ev.TEMPLATE)
    out=sample.with_columns(pl.Series('score',scores[d['template_order']]).cast(sample.schema['score']))
    path=ft.HERE/f'submission-history-covariance-{name}.parquet'
    with TemporaryDirectory(dir=ft.HERE) as tmp:
        pending=Path(tmp)/'submission.parquet';out.write_parquet(pending)
        replay=pl.read_parquet(pending)
        if not replay.equals(out) or not replay.select(ev.KEY).equals(sample.select(ev.KEY)) or replay.schema!=sample.schema:
            raise ValueError('Test roundtrip or roster mismatch')
        os.replace(pending,path)
    ev.write_report(ft.HERE/f'release-{name}.json',dict(rows=len(out),feeds=len(d['off'])-1,sha=ev.sha(path),parent=name,weight=weight,
                    held_sha=ev.sha(ft.HERE/'external.json'),public=None))


def main():
    x=ft.transform('val');d,parent,_,swa,_=parents.load_val();cal,cpar,_,cswa,_=parents.load_cal()
    models=basis_fit(x,d); raw={arm:correction(x,arm,m) for arm,m in models.items()}
    calrows=np.repeat(d['cal'],np.diff(d['off']));np.testing.assert_array_equal(d['f'][calrows],cal['f'])
    selection={}
    for name,base in (('public',cpar),('swa512',cswa)):
        nd={arm:[score(base,v[calrows],w,cal)['summary']['ndcg'] for w in GRID] for arm,v in raw.items()}
        selection[name]=dict(weight=GRID[int(np.argmax(nd['real']))],curves=nd)
    ev.write_report(ft.HERE/'selection.json',dict(selection=selection,grid=GRID,fit_sha=ev.sha(ft.HERE/'fit.json')))
    cohort=pl.read_parquet(ev.HERE/'weight_average/segment_gap/count-segments.parquet').sort('feed_id')
    np.testing.assert_array_equal(cohort['feed_id'].to_numpy(),d['f'][d['off'][:-1]])
    frequency=cohort['highest_positive_history_count'].to_numpy()
    out={}
    for name,base in (('public',parent),('swa512',swa)):
        out[name]={}
        for wave in ('early','late'):
            feeds=d[wave]; mask=np.repeat(feeds,np.diff(d['off']))
            block={k:d[k][mask] for k in ('f','i','y')};block['off']=starts(block['f'])
            ref=ev.assess(base[mask],block['f'],block['i'],block['y'],ev.official_scorer()); result={}
            for label,weight in (('selected',selection[name]['weight']),('unit',1.)):
                runs={arm:score(base[mask],v[mask],weight,block) for arm,v in raw.items()}
                delta=runs['real']['ndcg']-ref['ndcg'];cnt=frequency[feeds]
                diff={arm:ev.compare(runs['real'],other,block['y']) for arm,other in {'parent':ref,'mean':runs['mean'],'rotated':runs['rotated']}.items()}
                result[label]=dict(weight=weight,versus=diff,ndcg={a:b['summary']['ndcg'] for a,b in runs.items()},
                        segments={k:dict(feeds=int(m.sum()),delta=float(delta[m].mean())) for k,m in
                                  {'zero':cnt==0,'one_to_ten':(cnt>=1)&(cnt<=10),'above_ten':cnt>10}.items()})
            out[name][wave]=dict(parent=ref['summary']['ndcg'],**result)
    passed={name:all(versus['delta']>0 for w in out[name].values() for versus in w['selected']['versus'].values()) for name in out}
    ev.write_report(ft.HERE/'external.json',dict(waves=out,eligible=passed,selection_sha=ev.sha(ft.HERE/'selection.json')))
    for name,valid in passed.items():
        if valid:
            release(name,models,selection[name]['weight'])
    print('Covariance test',passed,{k:(selection[k]['weight'],[w['selected']['versus']['parent']['delta'] for w in v.values()]) for k,v in out.items()},flush=True)


if __name__=='__main__':
    main()
