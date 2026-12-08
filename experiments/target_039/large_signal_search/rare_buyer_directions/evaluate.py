"""Evaluate complete menus with a single frozen, earlier calibration and two issued parents."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import model as m
from ..retrieved_history_ranker import evaluate as ev, seed_pool
from ..retrieved_history_ranker.transfer_audit import chronological
from ..retrieved_history_ranker.v9_stream.complement16 import against_swa
from ..retrieved_history_ranker.weight_average.issued512_compare import frozen_mix


GRID=(0.,1/64,1/32,1/16,1/8)
ARMS=("real","sham")


def read(path):
    return json.loads(path.read_text())


def inputs(split,keys):
    note=read(m.HERE/f"{split}-inputs.json")
    file=m.WORK/f"{split}.parquet"
    if (note["sha"]!=m.sha(file) or note["protocol_sha"]!=m.PROTOCOL
            or m.sha(m.HERE/"protocol.md")!=m.PROTOCOL or note["weights"]!=read(m.HERE/"fit.json")["weights"]):
        raise ValueError("Input provenance changed")
    frame=pl.read_parquet(file)
    if (not frame.select(ev.KEY).cast(keys.schema).equals(keys) or frame.height!=note["rows"]
            or not np.isfinite(frame.select(ARMS).to_numpy()).all()):
        raise ValueError("Candidate axes differ")
    x={s:frame[s].to_numpy() for s in (*ARMS,"active")}
    assert not np.any(x["real"][~x["active"]]) and not np.any(x["sham"][~x["active"]])
    return x,note


def mix(base,signal,off,dose,scale):
    if dose==0:
        return base
    return (ev.standardized(base,off)+dose*signal.astype("f8")/scale).astype("f4")


def select():
    keys,y,off,parents=chronological.calibration_data()
    canonical,full_off=seed_pool.canonical('val')
    with np.load(ev.DATA) as data:
        mask=np.repeat(data['cal'],np.diff(full_off))
    if not canonical.filter(pl.Series(mask)).cast(keys.schema).equals(keys):
        raise ValueError("Wrong calibration keys")
    x,note=inputs('val',canonical)
    base=parents['chronological_refit']
    scales={s:float(np.sqrt(np.mean(x[s][mask & x['active']].astype('f8')**2))) for s in ARMS}
    if min(scales.values())<=0:
        raise ValueError("No identifiable preference residual in calibration")
    f,i=(keys[k].to_numpy() for k in ev.KEY)
    judge=ev.official_scorer()
    scores=[ev.assess(mix(base,x['real'][mask],off,w,scales['real']),f,i,y,judge)['summary']['ndcg'] for w in GRID]
    selected=GRID[int(np.argmax(scores))]
    result=dict(protocol_sha=m.PROTOCOL,features_sha=note['sha'],model_sha=note['weights'],
                chronological_surrogate_sha=ev.sha(chronological.SCORES),calibration_feeds=len(off)-1,
                calibration_rows=len(y),active_rows=int(x['active'][mask].sum()),full_ndcg=scores,grid=list(GRID),
                rms=scales,dose=selected,selection="Maximum chronological kernel full NDCG; smallest dose in a tie.")
    m.freeze(m.HERE/'selection.json',result)
    print('selected',selected,scores,flush=True)


def validation():
    if ev.sha(ev.DATA)!=ev.DATA_SHA: raise ValueError("Different evaluation labels")
    with np.load(ev.DATA) as ar: pack=dict(ar)
    keys,off=seed_pool.canonical("val")
    x,note=inputs('val',keys)
    d=read(m.HERE/'selection.json')
    if d['features_sha']!=note['sha'] or d['grid']!=list(GRID) or d['dose']!=GRID[np.argmax(d['full_ndcg'])]:
        raise ValueError("Calibration selection changed")
    pub=read(ev.kernel.HERE/'submission.json')
    pubpath=ev.kernel.HERE/pub['file']
    if m.sha(pubpath)!=ev.PARENT_SHA: raise ValueError("Public parent changed")
    base=ev.parent_validation(pack,pub)
    swa,swa_val_sha=frozen_mix.finalized_swa(keys,off,np.ones(len(keys),bool),base,off)
    sreceipt,sfile=against_swa.issued()
    pknown=read(ev.kernel.HERE/'long_comparison.json')['waves']
    parents={'public':base,'swa512':swa}
    results={}
    judge=ev.official_scorer()
    for source,old in parents.items():
        predicted={k:mix(old,x[k],off,d['dose'],d['rms'][k]) for k in ARMS}
        waves={}
        for w in ('early','late'):
            sub=np.repeat(pack[w],np.diff(off))
            f,i,y=(pack[k][sub] for k in ('f','i','y'))
            stats={k:ev.assess(v[sub],f,i,y,judge) for k,v in {"parent":old,**predicted}.items()}
            nd={k:v["summary"]["ndcg"] for k,v in stats.items()}
            expected=pknown[w]['ndcg']['direct'] if source=='public' else sreceipt['waves'][w]['ndcg']['mean']
            np.testing.assert_allclose(nd['parent'],expected,rtol=0,atol=1e-12)
            exposed=x['active'][sub]
            off2=np.r_[0,np.flatnonzero(f[:-1]!=f[1:])+1,len(f)]
            supported=exposed & (x["real"][sub]!=0)
            deep=supported&(y>0)&(stats['parent']['rank']>30)
            waves[w]=dict(feeds=len(off2)-1,rows=len(y),ndcg=nd,
                          eligible_candidates=int(exposed.sum()),nonzero_candidates=int(supported.sum()),
                          eligible_feeds=int(np.add.reduceat(exposed.astype('i4'),off2[:-1]).astype(bool).sum()),
                          positives=int(y.sum()),supported_positives=int((supported&(y>0)).sum()),
                          supported_deep_positives=int(deep.sum()),
                          supported_deep_to_top30=int((deep&(stats['real']['rank']<=30)).sum()),
                          vs_parent=ev.compare(stats['real'],stats['parent'],y),
                          vs_control=ev.compare(stats['real'],stats['sham'],y),
                          control_vs_parent=ev.compare(stats['sham'],stats['parent'],y))
        passed=d['dose']>0 and all(waves[w][k]['delta']>0 for w in waves for k in ('vs_parent','vs_control'))
        results[source]=dict(waves=waves,eligible=passed)
    result=dict(official_archive_sha=ev.DATA_SHA,protocol_sha=m.PROTOCOL,selection_sha=m.sha(m.HERE/'selection.json'),
                val_features_sha=note['sha'],model_sha=note['weights'],dose=d['dose'],results=results,
                public_parent_sha=m.sha(pubpath),swa_parent_sha=m.sha(sfile),swa_val_sha=swa_val_sha)
    m.freeze(m.HERE/'validation.json',result)
    print({s:{w:(r['vs_parent']['delta'],r['vs_control']['delta']) for w,r in v['waves'].items()} for s,v in results.items()},flush=True)


def release():
    verdict=read(m.HERE/'validation.json')
    chosen=read(m.HERE/'selection.json')
    if m.sha(m.HERE/'selection.json')!=verdict['selection_sha'] or chosen['dose']!=verdict['dose']:
        raise ValueError("Different evaluation and frozen decision")
    winners=[s for s,v in verdict['results'].items() if v['eligible']]
    if not winners:
        print("No branch passed the frozen gate",flush=True)
        return
    if not (m.HERE/'test-inputs.json').is_file():
        m.predict('test')
    keys,off=seed_pool.canonical('test')
    x,note=inputs('test',keys)
    assert note['weights']==verdict['model_sha']
    _,swa=against_swa.issued()
    parent_files={'swa512':swa,'public':ev.kernel.HERE/read(ev.kernel.HERE/'submission.json')['file']}
    for s in winners:
        assert all(v[k]['delta']>0 for v in verdict['results'][s]['waves'].values() for k in ('vs_parent','vs_control'))
        ref=parent_files[s]; digest=m.sha(ref)
        expected=verdict['swa_parent_sha'] if s=='swa512' else verdict['public_parent_sha']
        if digest!=expected: raise ValueError("Submission parent changed")
        values=mix(ev.keyed_scores(ref,keys),x['real'],off,chosen['dose'],chosen['rms']['real'])
        out=m.HERE/f'submission-{s}-rare-buyer-directions.parquet'
        seed_pool.publish(keys.with_columns(pl.Series("score",values)),out,'test',keys)
        if not np.array_equal(ev.keyed_scores(out,keys).view('u4'),values.view('u4')):
            raise ValueError("Exported score bits differ")
        m.freeze(m.HERE/f'release-{s}.json',dict(sha=m.sha(out),validation_sha=m.sha(m.HERE/'validation.json'),
                  keys=len(keys),feeds=len(off)-1,all_scores_verified=True,parent_sha=digest,test_features=note['sha'],
                  test_template=m.sha(ev.TEMPLATE),checked_parent=s,public_score=None))
    print('Released',winners,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('select','verify','release'))
    {'select':select,'verify':validation,'release':release}[cli.parse_args().stage]()
