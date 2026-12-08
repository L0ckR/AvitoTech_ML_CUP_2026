"""Count test order and first-ten changes under a deterministic item-ID tie break."""
import json
import numpy as np
import polars as pl
from .fit import HERE
from .official import judge
from ....implicit_action_als.supervised_coverage.measure import PUBLIC_CUTOFF


def main():
    key=judge.KEYS
    newpath=HERE/'submission-joint-crossed-numeric-older-calibration.parquet'
    new=pl.read_parquet(newpath).sort(key);base=pl.read_parquet(judge.INCUMBENT).sort(key);assert new.select(key).equals(base.select(key))
    feed,item=(new[k].to_numpy() for k in key);o=base['score'].to_numpy();q=new['score'].to_numpy()
    st,n=judge.components(feed);labels=np.arange(len(q),dtype='i4')-np.repeat(st,n)+1
    def ranks(score):
        result=np.empty(len(score),'i4'); ix=np.lexsort((item,-score,feed));result[ix]=labels
        return result,ix[st]
    r0,t0=ranks(o);r1,t1=ranks(q);top10=np.add.reduceat(((r0<=10)!=(r1<=10)).astype('i4'),st)>0
    changed=np.add.reduceat((r0!=r1).astype('i4'),st)>0
    meta=pl.scan_parquet(str(judge.TEMPLATE.parent/'impressions/*.parquet')).select('feed_id','timestamp').sort('feed_id').collect()
    assert np.array_equal(feed[st],meta['feed_id'].to_numpy());is_public=meta['timestamp'].to_numpy()<=PUBLIC_CUTOFF;assert is_public.sum()==8580
    def calc(sel):
        rows=np.repeat(sel,n);return dict(feeds=int(sel.sum()),rows=int(rows.sum()),scores_changed=int(np.count_nonzero(q[rows]!=o[rows])),
            orders_changed=int(changed[sel].sum()),top1_changed=int(np.count_nonzero(t0[sel]!=t1[sel])),top10_set_changed=int(top10[sel].sum()),
            candidates_into_top10=int(np.count_nonzero(rows&(r0>10)&(r1<=10))),candidates_deep_into_top10=int(np.count_nonzero(rows&(r0>30)&(r1<=10))))
    result=dict(test_sha256=judge.digest(newpath),base_sha256=judge.digest(judge.INCUMBENT),cutoff=PUBLIC_CUTOFF,
                tie_break='item_id ascending within tied score',all=calc(np.ones(len(n),bool)),assumed_public=calc(is_public),remainder=calc(~is_public))
    judge.save(HERE/'test-changes.json',result);print(result,flush=True)

if __name__=='__main__':main()
