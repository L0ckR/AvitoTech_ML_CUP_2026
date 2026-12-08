"""CPU-only comparison of the registered CUDA milestone winner against the issued fullFT200."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from ... import graph_pool as graph,milestone_candidate as chooser
from .... import evaluate as ev,seed_pool
from ....weight_average import after_fullft

HERE=Path(__file__).resolve().parent
OUT=graph.pair.HERE
FUTURE=(512,1024,2048,3072,4096,5120)


def read(path):
    return json.loads(path.read_text())


def label(step,member):
    return f'graph-pool-42-666-{step}-source' if member=='pool' else f'{graph.cg.tag(int(member))}-{step}-source'


def wave_mask(data,name):
    return np.repeat(data[name],np.diff(data['off']))


def verified_scores(step,keys,off):
    provenance=graph.evidence(step)
    raw={};reports={};notes={}
    for member in ('pool','42','666'):
        name=label(step,member)
        report=read(OUT/f'{name}-metrics.json')
        path=graph.WORK/f'{name}-val.parquet' if member=='pool' else graph.train.PRED/f'{graph.cg.tag(int(member))}-{step}-val.parquet'
        if (Path(report['input_file'])!=path or report['input_sha256']!=ev.sha(path)
                or report['validation_sha256']!=ev.DATA_SHA or report['parent_sha256']!=ev.PARENT_SHA
                or report['rows_checked']!=len(keys)):
            raise ValueError(f'{member} has different validation keys, source or parent')
        raw[member]=ev.keyed_scores(path,keys);reports[member]=report
        if member!='pool':
            seed=int(member)
            notes[member]=read(graph.cg.job_for(seed)/f'{step}-val-source.json')
            basis=next(m['milestone_sha'] for m in provenance['members'] if m['seed']==seed)
            if (notes[member]!=report['graph_provenance'] or notes[member]['source_sha']!=basis
                    or notes[member]['forecast_sha']!=report['input_sha256']):
                raise ValueError('Single-seed score is not from the CUDA milestone weights')
    pooled=((ev.standardized(raw['42'],off)+ev.standardized(raw['666'],off))*.5).astype('f4')
    np.testing.assert_array_equal(pooled,raw['pool'])
    pool=reports['pool'];receipt=pool['pool_provenance']
    freeze=OUT/f'{label(step,"pool")}-calibration.json'
    if (receipt['forecasts']!=notes or receipt['model_lineage']!=provenance or receipt['variant']!='source'
            or receipt['split']!='val' or receipt['pooled_sha']!=pool['input_sha256'] or ev.sha(freeze)!=pool['calibration_record_sha']
            or read(freeze)['provenance']!=receipt or read(freeze)['selected_weight']!=pool['selected_weight']):
        raise ValueError('The original freeze, raw inputs or two-seed lineage differs')
    return raw,reports,provenance


def verify_selection(data,raw,reports,parent,card):
    off=data['off'];old_z=ev.standardized(parent,off); mixed={}; cal=wave_mask(data,'cal')
    rankings={}; curves={}
    for name,score in raw.items():
        report=reports[name];model_z=ev.standardized(score,off)
        if tuple(report['calibration_grid'])!=ev.GRID:raise ValueError('Unexpected calibrated dose grid')
        curve=[]
        f,i,y=(data[k][cal] for k in ('f','i','y'))
        for weight in ev.GRID:
            s=ev.mixture(parent[cal],score[cal],old_z[cal],model_z[cal],weight)
            curve.append(float(ev.assess(s,f,i,y)['ndcg'].mean()))
        np.testing.assert_allclose(curve,report['calibration_full_ndcg'],rtol=0,atol=1e-12)
        chosen=ev.GRID[np.argmax(curve)]
        if chosen!=report['selected_weight']:raise ValueError('Not the documented minimum maximizing weight')
        mixed[name]=ev.mixture(parent,score,old_z,model_z,chosen)
        rankings[name]=max(curve)
        curves[name]=dict(weight=chosen,calibration=max(curve),input_sha=report['input_sha256'])
    chosen=max(raw,key=rankings.get)
    if card['selected_on_calibration']!=chosen or card['weight']!=curves[chosen]['weight']:
        raise ValueError('Registered GPU winner differs from calibration')
    return mixed,curves,chosen


def terminal_card(step):
    file=OUT/f'candidate-{step}.json'
    if not file.is_file():return False
    c=read(file)
    # select() first publishes the positive gate, then computes/publishes any required single-member test forecast.
    return not c['eligible'] or 'release' in c


def run(step):
    if not terminal_card(step):raise ValueError('CUDA selection or test receipts still incomplete')
    file=OUT/f'candidate-{step}.json'
    card=read(file)
    if card['step']!=step or card['reference_sha']!=chooser.REFERENCE_SHA or card['pool_200_sha']!=chooser.POOL_200_SHA:
        raise ValueError('Different original milestone references')
    if ev.sha(ev.DATA)!=ev.DATA_SHA:raise ValueError('Validation data changed')
    keys,off=seed_pool.canonical('val')
    with np.load(ev.DATA) as source:data=dict(source)
    ev.validate_groups(data)
    raw,reports,lineage=verified_scores(step,keys,off)
    base=ev.parent_validation(data,read(ev.kernel.HERE/'submission.json'))
    mixed,cal,chosen=verify_selection(data,raw,reports,base,card)
    parent,ext,rows,ftproof=after_fullft.fullft_external(keys,data,base)
    earlier=chooser.cpu_release.HERE/'cpu-42-128-validation.json'
    if card['reference_metrics_sha']!=ev.sha(earlier):raise ValueError('Wrong original CPU42/128 reference')
    cpu=read(earlier)['waves'];graph200=chooser.issued_pool()
    judge=ev.official_scorer()
    measured={};all_waves={k:{} for k in raw};yext=data['y'][rows]
    for wave in ('cal','early','late'):
        mask=wave_mask(data,wave)
        f,i,y=(data[k][mask] for k in ('f','i','y'))
        for member,score in mixed.items():
            values=ev.assess(score[mask],f,i,y,judge)
            nd=values['summary']['ndcg'];r=reports[member]['waves'][wave]
            np.testing.assert_allclose([nd,nd-cpu[wave]['vs_issued']['ndcg'],nd-graph200[wave]],
                                      [r['selected_ndcg'],card['deltas'][member][wave],card['deltas_vs_200'][member][wave]],atol=1e-12,rtol=0)
            all_waves[member][wave]=nd
            if wave!='cal' and member==chosen:
                m=mask[rows]; ft=ev.assess(parent[m],f,i,yext[m],judge)
                np.testing.assert_allclose(ft['summary']['ndcg'],ftproof['waves'][wave]['candidate'],atol=1e-12,rtol=0)
                pair=ev.compare(values,ft,y)
                measured[wave]=dict(feeds=len(values['ndcg']),candidates=len(y),candidate=nd,ft200=ft['summary']['ndcg'],
                            **{k:pair[k] for k in ('delta','top1_helped','top1_hurt','top1_changed','feeds_helped','feeds_hurt')})
    original=reports[chosen]
    original_ok=original['eligible'] and all(card['deltas'][chosen][q]>0 and card['deltas_vs_200'][chosen][q]>0 for q in measured)
    if card['eligible']!=original_ok or (card.get('release') is not None and card['release']!=original.get('release')):
        raise ValueError('Final release does not match the calibrated member and older gate')
    file_receipt=None
    if 'release' in original:
        from .test_file import check_test
        file_receipt=check_test(step,chosen,card['weight'],original['release'])
    beats_ft=all(v['delta']>0 for v in measured.values())
    result=dict(step=step,member=chosen,weight=card['weight'],original_candidate_sha=ev.sha(file),ft200_test_sha=after_fullft.ISSUED_FT,
                ft200_external_forecasts=ftproof['inputs'],measured_winner_on_calibration=cal,all_registered_waves=all_waves,
                graph_lineage=lineage,waves=measured,registered_milestone_file=card.get('release',{}).get('path'),
                checked_selected_member_test=file_receipt,registered_older_reference_gate=original_ok,beats_temporal_ft_on_both=beats_ft,
                supports_submission=bool(original_ok and beats_ft and file_receipt and card.get('release')))
    dest=HERE/f'comparison-{step}.json'
    if dest.exists() and result!=read(dest):raise ValueError('The previously verified result changed')
    ev.write_report(dest,result)
    print(step,chosen,card['weight'],measured,'ready',result['supports_submission'],flush=True)
    return result


def wait(first):
    indexes=tuple(i for i in FUTURE if i>=first)
    with (HERE/'watch.lock').open('a') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for step in indexes:
            ev.write_report(HERE/'watch-status.json',dict(pid=os.getpid(),phase='waiting',step=step))
            print('Watching CUDA milestone',step,flush=True)
            while not terminal_card(step):time.sleep(10)
            run(step)
        ev.write_report(HERE/'watch-status.json',dict(pid=os.getpid(),phase='complete',step=indexes[-1]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,choices=(256,*FUTURE),required=True)
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.wait:wait(args.step)
    else:run(args.step)
