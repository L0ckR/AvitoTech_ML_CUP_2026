"""Rank-recovery ceiling from the support of strictly earlier personal snapshots."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from .stage import EV,HERE,WORK
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,ranked_metrics,transfer,official_scorer
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RECENT
from ..organic_choices.evaluate import baselines

def load_past():
    result=defaultdict(list)
    for r in pl.read_parquet(WORK/'past.parquet',columns=['user_id','timestamp',*EV[:4]]).iter_rows():
        uid,ts,*history=r
        assert uid>0
        result[uid].append((ts,list(zip(*history))))
    return result


def coverage(name,past):
    source=pl.read_parquet(WORK/f'{name}.parquet',columns=['feed_id','timestamp','user_id','item_id',*EV[:4]]).sort('feed_id')
    flags=np.zeros((len(source),4),bool)
    for k,(_,ts,uid,items,*history) in enumerate(source.iter_rows()):
        if not uid or len(history[0])!=256:
            continue
        snapshots=[row for row in past.get(uid,()) if row[0]<ts]
        if not snapshots:
            continue
        flags[k,0]=True
        now=list(zip(*history)); seen=set(history[0]); candidates=set(items)
        for _,event in snapshots:
            unseen={e[0] for e in event if e[0]>0 and e[0] not in seen}
            if not unseen: continue
            flags[k,1]=True
            if unseen&candidates: flags[k,3]=True
            # Common suffix/prefix of at least eight complete item/category/action/source
            # tuples is a timing anchor. Include only genuinely additional IDs past that boundary.
            for length in range(min(len(now),len(event)),7,-1):
                if now[-length]==event[0] and now[-length:]==event[:length]:
                    if any(e[0] in unseen for e in event[length:]):flags[k,2]=True
                    break
    f=source['feed_id'].to_numpy();n=source['item_id'].list.len().to_numpy().astype('i8')
    with np.load(WORK/f'memory-{name}.npz') as data:
        np.testing.assert_array_equal(f,data['feed']);np.testing.assert_array_equal(n,data['n'])
        np.testing.assert_array_equal(flags[:,1],data['old_ids']>0)
        np.testing.assert_array_equal(flags[:,2],data['verified_old_ids']>0)
        np.testing.assert_array_equal(flags[:,3],np.maximum.reduceat(data['exact'],np.r_[0,n.cumsum()[:-1]]))
    keys=['returning_with_full_history','any_new_historical_item','suffix_verified_new_id','new_historical_id_also_current_candidate']
    return f,source['timestamp'].to_numpy(),n,dict(zip(keys,flags.T,strict=True))


def main():
    past=load_past()
    f,t,n,masks=coverage('val',past)
    ft,tt,nt,mt=coverage('test',past)
    raw,_,_,models,_=baselines();keys,p1,p2=arrays('val')
    assert keys.equals(raw.select('feed_id','item_id').cast(keys.schema))
    rf,ids,y=(raw[k].to_numpy() for k in ('feed_id','item_id','target'))
    w=json.loads((RECENT/'results.json').read_text())['weights']['two_weights']
    base=apply(models['choice_release'],p1,p2,rf,w)
    st,sz=components(rf);np.testing.assert_array_equal(f,rf[st]);np.testing.assert_array_equal(n,sz)
    assert np.all(np.add.reduceat(y,st)>0)
    nd,_=ranked_metrics(base,rf,ids,y)
    bins=json.loads(BINS.read_text())['bins']
    output={'validation':{},'test':{},
            'oracle':'Original ranking outside covered feeds. Inside, sort all positives before all negatives (NDCG=1).',
            'test_bound':'With unknown nonempty binary labels the original NDCG is at least 1/log2(n+1), attained by a single positive at the last rank. The maximum gain on a covered n-candidate slate is 1 minus this value, zero outside it. This is an attainable upper bound for some unknown labels.',
            'support':'Complete 256-event current history; earlier train snapshot strictly precedes current feed and has same known buyer. The broad variant requires an absent positive item ID in that snapshot. The suffix-verified variant additionally matches at least eight item/category/type/source tuples between current suffix and old prefix and finds a new ID past the boundary.'}
    for label,z in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        report={}; rows=np.repeat(z,n)
        np.testing.assert_allclose(nd[z].mean(),official_scorer()(pl.DataFrame(dict(feed_id=rf[rows],score=base[rows],target=y[rows])))['ndcg'],rtol=0,atol=1e-12)
        for k,m in masks.items():
            gap=np.where(m[z],1-nd[z],0)
            report[k]={'covered':int(m[z].sum()),'delta_if_perfect_on_covered':float(gap.mean()),
                       'public_length_weighted_delta':float(transfer(gap,n[z],bins)),
                       'share_of_available_error_needed_for_0_01':.01/float(gap.mean()) if gap.max()>0 else None}
        output['validation'][label]={'feeds':int(z.sum()),'two_bank_baseline':float(nd[z].mean()),'scenarios':report}
    for label,z in [('full',np.ones(len(ft),bool)),('public',tt<=1790497920),('private',tt>1790497920)]:
        if label=='public':assert z.sum()==8580
        report={}
        for k,m in mt.items():
            max_gain=np.where(m[z],1-1/np.log2(nt[z]+1),0)
            report[k]={'covered':int(m[z].sum()),'share':float(m[z].mean()),
                       'attainable_lower_upper_for_unknown_labels':[0.,float(max_gain.mean())]}
        output['test'][label]={'feeds':int(z.sum()),'scenarios':report}
    (HERE/'coverage_oracle.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k in ('validation','test')},indent=2),flush=True)

if __name__=='__main__':main()
