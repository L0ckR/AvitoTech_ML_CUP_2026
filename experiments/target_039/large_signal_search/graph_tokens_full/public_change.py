"""Verify actual public candidate moves from both saved submissions with exact binary-label delta bounds."""
import hashlib,json
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.bridge.test_bound import per_feed,exhaustive_check
from ..choice_expert.evaluate import components
from .data import HERE,KEY,write

def main():
    data=json.loads((HERE/'gain-replace-submission.json').read_text());p=HERE/data['file']
    ancestor=HERE.parent/'exact_covisits/recent/submission-choice-covisits-two-periods.parquet'
    for path,expected in [(p,data['sha256']),(ancestor,data['public_parent_sha256'])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    prev,cur=[pl.read_parquet(path).sort(KEY) for path in (ancestor,p)]
    assert prev.select(KEY).equals(cur.select(KEY))
    meta=pl.read_parquet('/tmp/avito-ml-cup-2026/neural-raw/test/impressions/*.parquet',columns=['feed_id','timestamp']).sort('feed_id')
    f,i,old=[prev[k].to_numpy() for k in [*KEY,'score']];new=cur['score'].to_numpy()
    st,n=components(f);np.testing.assert_array_equal(f[st],meta['feed_id'].to_numpy())
    ifirst=meta['timestamp'].to_numpy()<=1790497920
    assert ifirst.sum()==8580
    measures=[];samples=0
    for j,k in zip(st,n):
        sl=slice(j,j+k);range_,_,_,ties,_,_,moved,winner=per_feed(old[sl],new[sl],i[sl])
        a=np.lexsort((i[sl],-old[sl]));b=np.lexsort((i[sl],-new[sl]))
        shift=len(set(a[:10])-set(b[:10]));large=len(set(a[30:])&set(b[:10]))
        if samples<12 and k<=10 and range_[1]>0:
            np.testing.assert_allclose(exhaustive_check(old[sl],new[sl]),range_,rtol=0,atol=2e-14);samples+=1
        measures.append([*range_,ties,moved,winner,shift,large])
    rows=np.asarray(measures)
    out={}
    for name,m in [('public',ifirst),('all',np.ones(len(st),bool))]:
        s=rows[m];lo,hi=s[:,:2].mean(0)
        out[name]=dict(feeds=int(m.sum()),lower=float(lo),upper=float(hi),changed_first=int(s[:,4].sum()),
                       any_order_change=int((s[:,3]>0).sum()),changed_items=int(s[:,3].sum()),feeds_top10_set_changed=int((s[:,5]>0).sum()),
                       deep_entries_top10=int(s[:,6].sum()),feeds_with_disputed_ties=int((s[:,2]>0).sum()))
    out['public']['possible_ndcg_if_known_incumbent']=list(.3727161009+np.asarray([out['public']['lower'],out['public']['upper']]))
    out['exhaustive_slates_checked']=samples
    write(HERE/'public-change.json',out);print(out,flush=True)
if __name__=='__main__':main()
