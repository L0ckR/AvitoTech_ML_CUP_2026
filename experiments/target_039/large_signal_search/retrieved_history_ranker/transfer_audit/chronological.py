"""Freeze a calibration-only sensitivity dose on a wholly chronological early r02 surrogate."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import polars as pl

from .. import evaluate as ev
from .audit import HERE
from ...target_guided_updates.evaluate import assess

SURROGATE = HERE.parents[1] / 'input_information/buyer_bagging/earlier/surrogate-export.json'
SCORES = Path('/tmp/avito-buyer-bagging-earlier/surrogate-early.npz')


def calibration_data():
    if ev.sha(ev.DATA)!=ev.DATA_SHA or ev.sha(SCORES)!=json.loads(SURROGATE.read_text())['array_file_sha256']:
        raise ValueError('Frozen projection or calibration keys have changed')
    with np.load(ev.DATA) as packed:
        off=packed['off']; keep=np.repeat(packed['cal'],np.diff(off)); t=packed['t'][off[:-1]]
        all_f,all_i=packed['f'],packed['i']
        # This interface never passes any external label to the weight selector.
        f,i,y=all_f[keep],all_i[keep],packed['y'][keep]
    with np.load(SCORES) as held:
        rr=held['rows']; folds=held['row_fold']
        if not np.array_equal(held['feed_id'],all_f[rr]) or not np.array_equal(held['item_id'],all_i[rr]):
            raise ValueError('Archived surrogate candidate mismatch')
        if np.intersect1d(rr[folds>=0],np.flatnonzero(keep)).size:
            raise ValueError('A calibration row belonged to surrogate training')
        subset=keep[rr]
        if not np.array_equal(rr[subset],np.flatnonzero(keep)) or (folds[subset]>=0).any():
            raise ValueError('Incomplete calibration roster')
        ft=held['with_full2pass'][subset]; source=held['prior'][subset]
        fitfeeds=np.unique(all_f[rr[folds>=0]])
        train=np.isin(all_f[off[:-1]],fitfeeds)
        with np.load(ev.kernel.VAL) as axis:
            np.testing.assert_array_equal(all_f[off[:-1]],axis['feed'])
            u=axis['uid']; sel=keep[off[:-1]]
            if len(fitfeeds)!=3769 or t[train].max()>=t[sel].min() or np.intersect1d(u[train&(u>0)],u[sel&(u>0)]).size:
                raise ValueError('Buyer/date isolation failed')
    starts=np.r_[0,1+np.flatnonzero(f[1:]!=f[:-1]),len(f)]
    if len(starts)!=2525: raise ValueError('Expected 2524 full calibration slates')
    return pl.DataFrame({'feed_id':f,'item_id':i}), y, starts, {'chronological_refit':ft,'frozen_production':source}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('forecast',type=Path); p.add_argument('--name',required=True)
    args=p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+',args.name): raise ValueError('Invalid run name')
    keys,y,off,bases=calibration_data()
    forecasts=pl.scan_parquet(args.forecast).select(*ev.KEY,'score')
    # Keep even completely absent/broken rows visible for an explicit error rather than an inner join.
    sub=keys.join(forecasts.collect(),on=ev.KEY,how='left',validate='1:1',maintain_order='left')
    raw=sub['score'].to_numpy()
    if raw.dtype!=np.float32 or not np.isfinite(raw).all() or not sub.select(ev.KEY).equals(keys):
        raise ValueError('Missing original calibration scores')
    zraw=ev.standardized(raw,off); f,i=(keys[k].to_numpy() for k in ev.KEY)
    judge=ev.official_scorer()
    result=dict(calibration_feeds=2524, rows=len(keys), source_sha=ev.sha(SCORES),
                forecast_sha=ev.sha(args.forecast), parent_fit_feeds=3769, only_cal_labels=True,
                deployment_equivalent=False, grid=list(ev.GRID), weights={})
    for name,b in bases.items():
        zbase=ev.standardized(b,off)
        curve=[float(assess(ev.mixture(b,raw,zbase,zraw,w),f,i,y)['ndcg'].mean()) for w in ev.GRID]
        best=int(np.argmax(curve))
        value=ev.mixture(b,raw,zbase,zraw,ev.GRID[best])
        verified=assess(value,f,i,y,judge)['summary']['ndcg']
        np.testing.assert_allclose(verified,curve[best],atol=1e-12,rtol=0)
        result['weights'][name]=dict(weight=ev.GRID[best],curve=curve,ndcg=verified)
    dest=HERE/f'{args.name}-calibration.json'
    if dest.exists() and json.loads(dest.read_text())!=result:
        raise ValueError('This forecast name already has a different frozen outcome')
    ev.write_report(dest,result)
    print(dest,{k:v['weight'] for k,v in result['weights'].items()})

if __name__=='__main__':
    main()
