"""Freeze three co-visitation coefficients and dose first; independently evaluate later feeds."""
import argparse
import hashlib
import json

import numpy as np
from .. import evaluate as scoring
from ..population.build import arr, atomic_json
from ..population.features import cache_path
from ..population.readout import DOSES, fit_panel
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import assess,compare
from .build import HERE,WORK

ARMS={'seq_and_count':(0,1,2),'count_only':(1,)}


def load(*, work=WORK, receipt_dir=HERE):
    if scoring.sha(scoring.DATA)!=scoring.DATA_SHA:raise ValueError('Protected labels changed')
    with np.load(scoring.DATA) as packed:d=dict(packed)
    scoring.validate_groups(d)
    fs=[];items=[];inputs=[];shared=[]
    hp=hashlib.sha256()
    for k in range(64):
        vals=np.load(work/f'val-{k:03d}.npy',mmap_mode='r')
        hp.update(vals.tobytes())
        inputs.append(vals)
        fs.append(np.repeat(arr('val',k,'feed'),arr('val',k,'size')))
        items.append(arr('val',k,'iid'))
        shared.append(np.load(cache_path('val',k),mmap_mode='r')[:,9].astype(bool))
    f,i=np.concatenate(fs),np.concatenate(items);order=np.lexsort((i,f))
    np.testing.assert_array_equal(f[order],d['f']);np.testing.assert_array_equal(i[order],d['i'])
    features=np.concatenate(inputs)[order];shared=np.concatenate(shared)[order]
    receipt=json.loads((receipt_dir/'build.json').read_text())
    if hp.hexdigest()!=receipt['feature_sha256']:raise ValueError('Features stale')
    raw,b,fit,_=make_baseline()
    np.testing.assert_array_equal(raw['i'],d['i']);np.testing.assert_array_equal(raw['f'],d['f'])
    assert np.array_equal(fit,np.repeat(d['fit'],np.diff(d['off']))) and d['fit'].sum()==5006
    assert not np.any(d['fit']&(d['cal']|d['early']|d['late']))
    assert d['t'][fit].max()<d['t'][np.repeat(d['cal'],np.diff(d['off']))].min()
    receipt=json.loads((scoring.kernel.HERE/'submission.json').read_text())
    parent=scoring.parent_validation(d,receipt)
    return d,np.log1p(features[:,:3]),features,shared,b,fit,parent,hp.hexdigest()


def apply(zparent,parent,signal,dose):
    return parent if dose==0 else (zparent+dose*signal).astype('f4')


def measure(values,d,m,judge=None):
    return assess(values[m],d['f'][m],d['i'][m],d['y'][m],judge)


def freeze():
    d,x,_,__,b,fit,parent,sha=load();off=d['off'];m=np.repeat(d['cal'],np.diff(off))
    zparent=scoring.standardized(parent,off);ref=measure(parent,d,m)['ndcg'].mean()
    arms={}
    for name,fields in ARMS.items():
        signal,model=fit_panel(x[:,fields],b,d['y'],fit,off)
        curve=[float(measure(apply(zparent,parent,signal,w),d,m)['ndcg'].mean()) for w in DOSES]
        arms[name]=dict(model=model,fields=fields,cal_ndcg=curve,dose=DOSES[int(np.argmax(curve))])
    result=dict(arms=arms,grid=DOSES,parent_calibration_ndcg=float(ref),parent_public=scoring.PUBLIC,
                fit_feeds=5006,cal_feeds=int(d['cal'].sum()),inputs_sha256=sha,parent_sha256=scoring.PARENT_SHA)
    atomic_json(HERE/'frozen.json',result)


def reconstruct(x,fields,model,off):
    v=x[:,fields];n=np.diff(off)
    center=np.add.reduceat(v,off[:-1],axis=0)/n[:,None]
    z=((v-np.repeat(center,n,axis=0))/np.asarray(model['scale'])).astype('f4')
    w=np.asarray(model['coef'])
    return z@w[1:]/w[0]


def evaluate():
    frozen=json.loads((HERE/'frozen.json').read_text())
    d,x,raw,shared,_,__,parent,sha=load();off=d['off'];n=np.diff(off);zparent=scoring.standardized(parent,off)
    if (sha,scoring.PARENT_SHA)!=(frozen['inputs_sha256'],frozen['parent_sha256']):raise ValueError('Frozen lineage changed')
    judge=scoring.official_scorer();params=frozen['arms']
    signals={k:reconstruct(x,v['fields'],v['model'],off) for k,v in params.items()}
    chosen={k:apply(zparent,parent,signals[k],v['dose']) for k,v in params.items()}
    matched=apply(zparent,parent,signals['count_only'],params['seq_and_count']['dose'])
    waves={};coverage={}
    for phase in ('all','fit','cal','early','late'):
        mask=np.ones(len(n),bool) if phase=='all' else d[phase]
        m=np.repeat(mask,n);visible=raw[:,0]>0
        coverage[phase]=dict(feeds=int(mask.sum()),rows=int(m.sum()),positive_rows=int(d['y'][m].sum()),
            candidate_seen=int((m&(raw[:,1]>0)).sum()),sequential=int((m&visible).sum()),
            sequential_positive=int((m&visible&(d['y']>0)).sum()),
            feeds_with_sequential=int((mask&np.logical_or.reduceat(visible,off[:-1])).sum()),
            sequential_from_recent32=int((m&(raw[:,3]>0)).sum()),common_buyer_all_donors=int((m&shared).sum()),
            sequential_without_common_buyer=int((m&visible&~shared).sum()),
            common_buyer_without_sequential=int((m&shared&~visible).sum()))
        if phase in ('all','fit'):continue
        ref=measure(parent,d,m,judge);results={}
        for name,s in chosen.items():
            measured=measure(s,d,m,judge)
            results[name]=dict(ndcg=float(measured['ndcg'].mean()),**compare(measured,ref,d['y'][m]))
            if phase=='cal':
                np.testing.assert_allclose(results[name]['ndcg'],max(params[name]['cal_ndcg']),atol=1e-12,rtol=0)
        seq=measure(chosen['seq_and_count'],d,m);ctl=measure(matched,d,m)
        results['seq_vs_count_at_seq_dose']=compare(seq,ctl,d['y'][m])
        waves[phase]=dict(parent=float(ref['ndcg'].mean()),**results)
    report=dict(frozen_sha256=scoring.sha(HERE/'frozen.json'),coverage=coverage,waves=waves)
    atomic_json(HERE/'results.json',report)
    for k,v in waves.items():print(k,v['seq_and_count']['delta'],v['count_only']['delta'],v['seq_vs_count_at_seq_dose']['delta'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('freeze','evaluate'));args=parser.parse_args()
    (freeze if args.stage=='freeze' else evaluate)()
