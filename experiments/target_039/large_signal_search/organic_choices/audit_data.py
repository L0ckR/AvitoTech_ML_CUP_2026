"""Independently replay a random sample against the exact IDs and ordering in the raw list columns."""
import json
import numpy as np
import polars as pl
from .data import WORK,HERE,H,ROSTER,RAW_VAL,RAW_TRAIN,CUT,embeddings


def run():
    with np.load(WORK/'train.npz') as pack: d=dict(pack)
    with np.load(WORK/'audit_sample.npz') as pack: s=dict(pack)
    count=len(s['pair']); org={}
    for path in json.loads(ROSTER.read_text()).values():
        q=(pl.scan_parquet(path).select('feed_id','timestamp','user_id',*H)
           .filter(pl.col('feed_id').is_in(pl.Series(s['feed']).unique().implode())).collect())
        for r in q.iter_rows(named=True): org[r['feed_id']]=r
    n=0; events=0
    for side in [0,1]:
        for pair in range(count):
            row=side*count+pair; sample=s['rows'][row]; other=s['rows'][(1-side)*count+pair]
            assert sample==d[['a','b'][side]][s['pair'][pair]]
            r=org[s['feed'][row]];assert r['user_id']==d['uid'][sample] and r['timestamp']==d['ts'][sample]
            assert (r['timestamp']>=CUT)==d['held'][s['pair'][pair]]
            assert r[H[0]].count(int(d['item'][sample]))==1 and int(d['item'][other]) not in r[H[0]]
            ix=[]; seen=set()
            for j,it in enumerate(r[H[0]]):
                if it>0 and it not in seen: ix.append(j);seen.add(it)
            p=int(s['depth'][row]); target=ix[p]; older=ix[p+1:p+17]
            assert r[H[0]][target]==d['item'][sample] and r[H[1]][target]==d['item_idx'][sample]
            assert r[H[2]][target]==d['cat'][sample] and all(z>target for z in older)
            for col,src in [('context_idx',H[1]),('context_cat',H[2]),('context_type',H[3]),('context_source',H[4])]:
                np.testing.assert_array_equal(d[col][sample,:len(older)],[r[src][j] for j in older])
                assert (d[col][sample,len(older):]==-1).all()
            events+=len(older);n+=1
    for a in range(0,len(d['a']),40000):
        sidx=slice(a,a+40000);left=d['a'][sidx]; right=d['b'][sidx]
        assert (d['uid'][left]!=d['uid'][right]).all()
        assert (d['group'][left]==d['group'][right]).all() and (d['cat'][left]==d['cat'][right]).all()
        for side in [left,right]:
            for target in [left,right]:
                assert not (d['context_idx'][side]==d['item_idx'][target,None]).any()
    val_u=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').unique().collect()['user_id'].to_numpy()
    assert not np.isin(d['uid'],val_u).any()
    assert not np.isin(d['uid'][d['ts']>=CUT],d['uid'][d['ts']<CUT]).any()
    assert len(np.unique(np.r_[d['a'],d['b']]))==len(d['item'])
    checks={'raw_replayed_reciprocal_pairs':count,'raw_replayed_targets':n,'raw_replayed_strictly_older_events':events,
            'sample_cross_target_occurrences_in_full_other_history':0,'full_pairs_checked':len(d['a']),
            'full_pairs_with_context_overlap_by_target_vector_index':0,'known_official_val_buyer_overlap':0,
            'earlier_later_buyer_overlap':0,'padding_matches_source':True}
    (HERE/'independent_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks,flush=True)


if __name__=='__main__': run()
