"""Rebuild temporal rosters using the official template and chronologically whole timestamp groups."""
import hashlib
import json
from datetime import date,datetime,timedelta,timezone
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.learner.fit import FIT_END,TUNE_END
from ...exact_covisits.release.features import TEMPLATE,TEST,VAL
from .bound import self_test

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-market-calendar')
MSK=timezone(timedelta(hours=3))
EPOCH=date(1970,1,1)


def official_public_mask(timestamp):
    """The unique nearest to 30% chronological prefix that retains complete timestamp groups."""
    timestamp=np.asarray(timestamp)
    if timestamp.ndim!=1 or not len(timestamp):
        raise ValueError('Missing test timestamps')
    t,n=np.unique(timestamp,return_counts=True)
    cumul=n.cumsum()
    # Integer arithmetic makes the test for a unique minimizing boundary exact.
    distance=np.abs(10*cumul-3*len(timestamp))
    winners=np.flatnonzero(distance==distance.min())
    if len(winners)!=1:
        raise ValueError('Ambiguous public boundary under the published rule')
    j=int(winners[0])
    return timestamp<=t[j],{'timestamp':int(t[j]),'moscow':datetime.fromtimestamp(int(t[j]),MSK).isoformat(),
            'target_fraction':0.3,'nearest_complete_prefix_sizes':list(map(int,cumul[max(0,j-1):j+2])),
            'whole_rounded_timestamp_groups':True}


def dated(feed,ts,sizes,eligible=None):
    days=(ts.astype('i8')+10800)//86400
    d,counts=np.unique(days,return_counts=True)
    by_date={}
    for value in np.arange(d.min(),d.max()+1):
        calendar=EPOCH+timedelta(days=int(value));on=days==value
        row={'weekday':calendar.strftime('%A'),'feeds':int(on.sum()),'candidate_rows':int(sizes[on].sum())}
        if eligible is not None:row['choice_triplets']=int(eligible[on].sum())
        by_date[str(calendar)]=row
    weekend=(days+3)%7>=5
    out={'feeds':len(feed),'unique_feed_ids':len(np.unique(feed)),'candidate_rows':int(sizes.sum()),
         'first_msk':datetime.fromtimestamp(int(ts.min()),MSK).isoformat(),'last_msk':datetime.fromtimestamp(int(ts.max()),MSK).isoformat(),
         'weekend_feeds':int(weekend.sum()),'weekend_share':float(weekend.mean()),'dates_msk':by_date,
         'sha256_sorted_feed_ids_int32_le':hashlib.sha256(np.sort(feed.astype('<i4')).tobytes()).hexdigest()}
    assert out['unique_feed_ids']==len(feed) and sum(x['feeds'] for x in by_date.values())==len(feed)
    if eligible is not None:
        out['choice_triplets']=int(eligible.sum());out['weekend_choice_triplets']=int((eligible&weekend).sum())
    return out


def read_input(path):
    return pl.read_parquet(str(path/'*.parquet'),columns=['feed_id','timestamp','item_id']).sort('feed_id')


def main():
    val=read_input(VAL);test=read_input(TEST)
    template=pl.read_parquet(TEMPLATE,columns=['feed_id','item_id']).sort('feed_id','item_id')
    assert template.equals(test.select('feed_id','item_id').explode('item_id').sort('feed_id','item_id'))
    valf,valts=val['feed_id'].to_numpy(),val['timestamp'].to_numpy()
    vsize=val['item_id'].list.len().to_numpy()
    with np.load('/tmp/avito-choice-expert/val.npz') as d:
        np.testing.assert_array_equal(valf,d['feed']);np.testing.assert_array_equal(valts,d['timestamp'])
    tf,ts=test['feed_id'].to_numpy(),test['timestamp'].to_numpy()
    size=test['item_id'].list.len().to_numpy()
    public,boundary=official_public_mask(ts)
    existing=json.loads((HERE.parents[1]/'source_audit/transport.json').read_text())
    np.testing.assert_array_equal(public,ts<=existing['public_cutoff'])
    assert int(public.sum())==8580 and (~public).sum()==20015 and size[public].sum()==888896
    with np.load(WORK/'source.npz') as z:
        sfeed,sts,sn,uid,tri=(z[k] for k in ('feed_id','timestamp','size','user_id','tri'))
    assert len(np.unique(uid))==len(uid)==2442804
    validtri=np.all(tri>=0,axis=1)
    assert validtri.sum()==1487972
    report={'timezone':'Europe/Moscow (UTC+03:00 for all dates in this release)',
            'test_key_provenance':'All raw official test (feed_id,item_id) keys match the published sample_submission.parquet. No public/private membership column in published test schema; chronological membership reconstructed independently from the platform rule.',
            'official_rule':'https://ods.ai/competitions/avitotechrecsys2026','official_schema':'https://ods.ai/competitions/avitotechrecsys2026/dataset',
            'test_split':boundary,'test_boundary_matches_archived_cutoff':True,
            'test_pub':dated(tf[public],ts[public],size[public]),'test_private':dated(tf[~public],ts[~public],size[~public]),
            'source':dated(sfeed,sts,sn,validtri),'val':{},'validation_boundaries':{'FIT_END':FIT_END,'TUNE_END':TUNE_END},
            'order_bound_exhaustive_verification':self_test()}
    for name,m in [('oof_before',valts<=FIT_END),('early',(valts>FIT_END)&(valts<=TUNE_END)),('late',valts>TUNE_END)]:
        report['val'][name]=dated(valf[m],valts[m],vsize[m])
    assert report['test_pub']['weekend_feeds']==8580 and report['val']['early']['weekend_feeds']==report['val']['late']['weekend_feeds']==0
    (HERE/'roster.json').write_text(json.dumps(report,indent=2)+'\n')
    print(boundary,report['order_bound_exhaustive_verification'],flush=True)


if __name__=='__main__':main()
