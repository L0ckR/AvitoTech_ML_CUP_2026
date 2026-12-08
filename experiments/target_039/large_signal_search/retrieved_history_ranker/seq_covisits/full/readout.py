"""Evaluate strictly predeclared validation readouts for the complete train-source sequence index."""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import readout as pilot
from ... import evaluate as scoring
from ...population.build import atomic_json
from ...population.readout import DOSES,fit_panel
from ....target_guided_updates.evaluate import compare

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-retrieved-history-ranker/seq-covisits-full')
FROZEN32_SHA='1ead0ecc9457dc1dee5db2494ddf5be962b0f8413a81ad33e6058fc98e3b2ace'


def source32():
    path=HERE.parent/'frozen.json'
    if scoring.sha(path)!=FROZEN32_SHA:
        raise ValueError('Original 32-shard model parameters changed')
    source=json.loads(path.read_text())
    if source['parent_sha256']!=scoring.PARENT_SHA or tuple(source['grid'])!=DOSES:
        raise ValueError('Different base or calibration grid')
    return source


def checked_inputs(work,receipt_dir):
    receipt=json.loads((receipt_dir/'build.json').read_text())
    if receipt_dir==HERE and receipt['donor_parts']!=512:
        raise ValueError('The production readout requires the complete train source')
    expected_fields=('seq_cv_invd20','seq_cv_pop','seq_cv_norm','within20_recent32_audit')
    if (receipt['query_split'],receipt['query_parts'],receipt['query_feeds'],receipt['query_rows'],
        tuple(receipt['features']))!=('val',64,14423,1389971,expected_fields):
        raise ValueError('Unexpected validation feature schema')
    data=pilot.load(work=work,receipt_dir=receipt_dir)
    raw=data[2]
    if raw.dtype!=np.float32 or not np.isfinite(raw).all() or raw.shape!=(1389971,4):
        raise ValueError('Invalid four-column float32 covisitation input')
    return data


def freeze(work=WORK,receipt_dir=HERE,output=HERE):
    prior=source32()
    d,x,_,__,oof,fit,parent,h=checked_inputs(work,receipt_dir)
    off=d['off']
    mask=np.repeat(d['cal'],np.diff(off))
    zparent=scoring.standardized(parent,off)
    fitted={}
    for name,fields in pilot.ARMS.items():
        signal,model=fit_panel(x[:,fields],oof,d['y'],fit,off)
        curve=[float(pilot.measure(pilot.apply(zparent,parent,signal,dose),d,mask)['ndcg'].mean()) for dose in DOSES]
        fitted[name]=dict(fields=fields,model=model,dose=DOSES[int(np.argmax(curve))],cal_ndcg=curve)
    fixed={name:{key:arm[key] for key in ('model','dose','fields')} for name,arm in prior['arms'].items()}
    report=dict(refit_full=fitted,transfer32=fixed,grid=DOSES,fit_feeds=5006,cal_feeds=2524,
                parent_sha256=scoring.PARENT_SHA,parent_public=scoring.PUBLIC,
                prior_sha256=FROZEN32_SHA,prior_inputs_sha256=prior['inputs_sha256'],
                full_inputs_sha256=h,validation_sha256=scoring.DATA_SHA)
    atomic_json(output/'frozen.json',report)


def arm_scores(x,off,parent,zparent,arms):
    scored={}
    signals={}
    for name,params in arms.items():
        signals[name]=pilot.reconstruct(x,params['fields'],params['model'],off)
        scored[name]=pilot.apply(zparent,parent,signals[name],params['dose'])
    scored['count_at_sequence_dose']=pilot.apply(zparent,parent,signals['count_only'],arms['seq_and_count']['dose'])
    return scored


def density(raw,raw32,shared,d,feeds,rows):
    n=np.diff(d['off'])
    positive=d['y'].astype(bool,copy=False)
    visible,old=raw[:,0]>0,raw32[:,0]>0
    def summarize(inputs):
        hit=inputs[:,0]>0
        freq=inputs[rows,1]
        covered=np.add.reduceat(hit.astype('i4'),d['off'][:-1])[feeds]
        return dict(covered_rows=int((rows&hit).sum()),covered_positive_rows=int((rows&positive&hit).sum()),
                    feeds_with_witness=int((covered>0).sum()),covered_fraction=float(hit[rows].mean()),
                    covered_positive_fraction=float(hit[rows&positive].mean()),
                    per_feed_covered_fraction_quantiles=np.quantile(covered/n[feeds],[0,.25,.5,.75,1]).tolist(),
                    occurrence_count_quantiles=np.quantile(freq,[0,.25,.5,.75,.95,.99,1]).tolist(),
                    candidate_seen=int((freq>0).sum()),covered_by_recent32=int((rows&(inputs[:,3]>0)).sum()))
    return dict(feeds=int(feeds.sum()),rows=int(rows.sum()),positives=int((positive&rows).sum()),
                source32=summarize(raw32),source_full=summarize(raw),
                newly_covered=int((rows&visible&~old).sum()),no_longer_covered=int((rows&~visible&old).sum()),
                positive_newly_covered=int((rows&positive&visible&~old).sum()),
                positive_no_longer_covered=int((rows&positive&~visible&old).sum()),
                full_without_common_buyer=int((rows&visible&~shared).sum()))


def evaluate(work=WORK,receipt_dir=HERE,output=HERE):
    frozen_file=output/'frozen.json'
    models=json.loads(frozen_file.read_text())
    prior=source32()
    d,x,raw,shared,_,__,parent,h=checked_inputs(work,receipt_dir)
    d32,x32,raw32,_,__,___,oldparent,h32=pilot.load()
    if (h,h32,scoring.PARENT_SHA,FROZEN32_SHA,scoring.DATA_SHA)!=(
            models['full_inputs_sha256'],models['prior_inputs_sha256'],models['parent_sha256'],
            models['prior_sha256'],models['validation_sha256']):
        raise ValueError('Frozen tables, model, parent or validation labels changed')
    np.testing.assert_array_equal(parent,oldparent)
    for field in ('f','i','y','off'):
        np.testing.assert_array_equal(d[field],d32[field])
    off=d['off']; n=np.diff(off); zparent=scoring.standardized(parent,off)
    arms={'reference32':arm_scores(x32,off,parent,zparent,prior['arms']),
          'transfer32':arm_scores(x,off,parent,zparent,models['transfer32']),
          'refit_full':arm_scores(x,off,parent,zparent,models['refit_full'])}
    prev=json.loads((HERE.parent/'results.json').read_text())
    judge=scoring.official_scorer()
    waves={};coverage={}
    for period in ('all','fit','cal','early','late'):
        feeds=np.ones(len(n),bool) if period=='all' else d[period]
        mask=np.repeat(feeds,n)
        coverage[period]=density(raw,raw32,shared,d,feeds,mask)
        if period in ('all','fit'): continue
        ref=pilot.measure(parent,d,mask,judge); yy=d['y'][mask]
        per_mode={}; sequences={}
        for mode,variants in arms.items():
            measured={k:pilot.measure(v,d,mask,judge) for k,v in variants.items()}
            sequence=sequences[mode]=measured['seq_and_count']
            controls={k:compare(sequence,measured[k],yy) for k in ('count_only','count_at_sequence_dose')}
            per_mode[mode]={k:dict(ndcg=float(v['ndcg'].mean()),**compare(v,ref,yy)) for k,v in measured.items()}
            per_mode[mode]['seq_vs_counts']=controls
        for key in pilot.ARMS:
            np.testing.assert_allclose(per_mode['reference32'][key]['ndcg'],prev['waves'][period][key]['ndcg'],rtol=0,atol=1e-12)
            if period=='cal':
                np.testing.assert_allclose(per_mode['refit_full'][key]['ndcg'],max(models['refit_full'][key]['cal_ndcg']),rtol=0,atol=1e-12)
        waves[period]=dict(parent_ndcg=float(ref['ndcg'].mean()),modes=per_mode,
                           transfer32_vs_reference32=compare(sequences['transfer32'],sequences['reference32'],yy),
                           refit_full_vs_reference32=compare(sequences['refit_full'],sequences['reference32'],yy),
                           refit_full_vs_transfer32=compare(sequences['refit_full'],sequences['transfer32'],yy))
    atomic_json(output/'results.json',dict(frozen_sha256=scoring.sha(frozen_file),coverage=coverage,waves=waves))
    for name,w in waves.items():
        p=w['modes'];print(name,*[p[k]['seq_and_count']['delta'] for k in arms],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('freeze','evaluate'))
    args=parser.parse_args()
    (freeze if args.stage=='freeze' else evaluate)()
