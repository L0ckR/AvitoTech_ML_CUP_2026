"""Independent raw reconstruction of returned items and donor history linkage."""
from collections import defaultdict
import json
import numpy as np
import polars as pl

from .stage import WORK,HERE,ar,save,inventory,load


def source_rows(split,feeds,full=False):
    fields=['feed_id','user_id','timestamp','history__item_id']
    if full:fields+=['item_id','target','pos']
    ids=pl.Series('ids',np.unique(feeds).astype('i4'))
    if not len(ids):return {}
    rows=(pl.scan_parquet(list(inventory(split).values())).select(fields).filter(pl.col('feed_id').is_in(ids.implode())).collect())
    assert len(rows)==len(ids)
    return {int(d['feed_id']):d for d in rows.iter_rows(named=True)}


def main():
    rr=ar(WORK,'all-returns')
    with np.load(WORK/'roster.npz') as z:feed,ts,uid,ok,order,lo,high=[z[k] for k in ('feed','time','uid','allowed','order','start','until')]
    rng=np.random.default_rng(193654);g=rr[:,0]
    def subset(x,k):
        return rng.choice(x,min(len(x),k),replace=False).tolist() if len(x) else []
    chosen=np.unique(subset(np.unique(g),128)+subset(np.flatnonzero(ok&(high>lo)),128)+subset(np.flatnonzero(ok),64))
    donors=np.unique(np.concatenate([np.r_[a,order[lo[a]:high[a]]] for a in chosen]));raw=source_rows('train',feed[donors],True)
    total=0;hits=0
    for a in chosen:
        d=raw[int(feed[a])];older=order[lo[a]:high[a]]
        hist=set(d['history__item_id']);previous=set()
        for h in older:
            r=raw[int(feed[h])];assert r['user_id']==d['user_id'] and r['timestamp']<d['timestamp']
            previous.update(r['history__item_id'])
        agg=[]
        for it,p,y in zip(d['item_id'],d['pos'],d['target']):
            flag=int(it in hist)+2*int(it in previous)
            if it>0 and flag:agg.append((it,p,y,flag))
        gold=[tuple(row[[1,3,6,7]]) for row in rr[g==a]]
        assert sorted(agg)==sorted(gold);total+=len(d['item_id']);hits+=len(agg)
    source_cover=json.loads((HERE/'coverage.json').read_text())
    tests={}
    # Validate every small nonzero transfer quote directly from the raw recipient
    # history. For donor/source symmetry, repeat selection of the earliest outcome.
    for split,bank in [(s,k) for s in ('val','test') for k in ('full','prior_union')]:
        cases=source_cover['queries'][split][bank]['samples']
        rows=source_rows(split,[r['feed'] for r in cases])
        tested=0;needed=set()
        for ex in cases:
            q=rows[ex['feed']]
            assert ex['anchor'] in q['history__item_id'] and ex['anchor']!=ex['item']
            matches=rr[(rr[:,1]==ex['item'])&(rr[:,6]==ex['selected_or_skipped'])]
            covered=False
            for x in matches:
                a=x[0]
                if uid[a]==q['user_id'] or ts[a]>=q['timestamp'] or not (x[6] or x[3]<x[4]):continue
                for h in np.r_[a,order[lo[a]:high[a]]]:
                    needed.add(int(h))
        src=source_rows('train',feed[np.asarray(sorted(needed),'i4')],True)
        for ex in cases:
            q=rows[ex['feed']];found=False
            for x in rr[(rr[:,1]==ex['item'])&(rr[:,6]==ex['selected_or_skipped'])]:
                a=x[0]
                if uid[a]==q['user_id'] or ts[a]>=q['timestamp'] or not (x[6] or x[3]<x[4]):continue
                saw_a=False;saw_h=False
                for h in np.r_[a,order[lo[a]:high[a]]]:
                    d=src[int(feed[h])]
                    has_a=ex['item'] in d['history__item_id'];has_h=ex['anchor'] in d['history__item_id']
                    saw_a|=has_a;saw_h|=has_h
                    if has_a and has_h:found=True;break
                if bank=='prior_union' and saw_a and saw_h:found=True
                if found:break
            assert found;tested+=1
        tests[split+'_'+bank]=dict(anchored_rows_replayed=tested,raw_recipient_feeds=len(rows),raw_donor_snapshots=len(src))
    save('audit.json',dict(verified_donor_feeds=len(chosen),raw_snapshots_opened=len(raw),source_candidate_rows=total,
         returned_correspondences_independently_found=hits,source_history_or_position_disagreements=0,queries=tests))


if __name__=='__main__':main()
