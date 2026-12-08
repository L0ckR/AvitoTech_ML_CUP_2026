"""Count unique supervised keys and independently replay raw rows across snapshot intervals."""
import json
import hashlib
from pathlib import Path
import numpy as np
import polars as pl
from ...sequential_transducer.stage import inventory
from .stage import HERE,WORK,write

NAMES=('user_id','prior_feed_id','later_feed_id','prior_shard','prior_local_feed','later_shard','later_local_feed',
       'prior_timestamp','later_timestamp','history_target_slot','item_id','candidate_slot','candidate_position','native_later4_negative_id',
       'same_category_zero','same_category_position10','same_category_above','same_category_cos_to_both_hist70','same_category_near_target85',
       'strict_near85_position10','n_history_context','native_later4_in_category_ground_truth_zeros','added_prefix_has_8_more')
BANDS=('up_to_1h','1h_to_24h','1d_to_7d','more_than_7d')


def main():
    a=np.memmap(WORK/'confirmed-menus.bin',dtype='i4',mode='r').reshape(-1,len(NAMES))
    assert len(a)==617674
    gap=a[:,8]-a[:,7]; band=np.searchsorted([3600,86400,7*86400],gap)
    key=(a[:,1].astype('i8')<<32)|a[:,10];assert len(np.unique(key))==len(a)
    def count(m):
        v=a[m];return dict(feed_item=len(v),feeds=len(np.unique(v[:,1])),users=len(np.unique(v[:,0])),
            distinct_items=len(np.unique(v[:,10])),at_least_3_same_cat=int((v[:,14]>=3).sum()),
            at_least_3_within_10=int((v[:,15]>=3).sum()),at_least_3_above_A=int((v[:,16]>=3).sum()),
            at_least_3_cos85_and_near_position=int((v[:,19]>=3).sum()),strict_feeds=len(np.unique(v[v[:,19]>=3,1])),
            strict_buyers=len(np.unique(v[v[:,19]>=3,0])),native_later4_available=int((v[:,13]>=0).sum()),
            native_later4_is_same_cat_logged_zero=int(v[:,21].sum()))
    counts={k:count(band==j) for j,k in enumerate(BANDS)}
    rng=np.random.default_rng(20944)
    take=[]
    for b in range(4):
        for hard in (False,True):
            pool=np.flatnonzero((band==b)&((a[:,19]>=3)==hard)&(a[:,3]<24)&(a[:,5]<24))
            take.extend(rng.choice(pool,size=min(len(pool),16),replace=False).tolist())
    selected=a[take]
    ids=np.unique(np.r_[selected[:,1],selected[:,2]])
    hist=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
    cand=['item_id','item_id__embedding_idx','category_id','pos','target']
    parts=np.unique(np.r_[selected[:,3],selected[:,5]])
    sources=inventory('train');files=[str(sources[int(p)]) for p in parts]
    raw=(pl.scan_parquet(files).select('feed_id','user_id','timestamp',*cand,*hist)
         .filter(pl.col('feed_id').is_in(pl.Series(ids).implode())).collect())
    lookup={r['feed_id']:r for r in raw.iter_rows(named=True)}
    z={'sample_confirmed_positives':len(selected),'sample_strict':int((selected[:,19]>=3).sum()),
       'source_raw_shards':len(parts),'matched_unique_raw_anchor_8':0,'targets_also_in_pre_history_beyond128':0,'verified_raw_binary_competitors':0}
    vec=None
    for row in selected:
        user,f,nf,part,lo,npart,nlo,t,t2,j,item,slot,pos=row[:13]
        old,new=lookup[f],lookup[nf]
        assert old['user_id']==new['user_id']==user and (old['timestamp'],new['timestamp'])==(t,t2)
        assert old['item_id'][slot]==item and old['pos'][slot]==pos and old['target'][slot]==1
        assert new[hist[0]][j]==item and old['item_id__embedding_idx'][slot]==new[hist[1]][j]
        assert old['item_id'].count(item)==1 and item not in old[hist[0]][:128]
        z['targets_also_in_pre_history_beyond128']+=int(item in old[hist[0]][128:])
        def tokens(r):
            return list(zip(*(r[k][:128] for k in (hist[0],hist[2],hist[3],hist[4]))))
        pre,post=tokens(old),tokens(new)
        found=[k for k in range(len(post)-7) if post[k:k+8]==pre[:8]]
        assert len(found)==1 and j<found[0] and sum(int(e[0]==item) for e in post[:found[0]])==1
        nmatch=min(16,len(post)-found[0]);assert pre[:nmatch]==post[found[0]:found[0]+nmatch]
        z['matched_unique_raw_anchor_8']+=1
        category=old['category_id'][slot]
        B=[k for k,(iid,ix,cat,label) in enumerate(zip(*[old[v] for v in (cand[0],cand[1],cand[2],cand[4])]))
           if label==0 and cat==category and ix>=0 and old['item_id'].count(iid)==1]
        nearby=[k for k in B if abs(old['pos'][k]-pos)<=10]
        assert len(B)==row[14] and len(nearby)==row[15]
        if vec is None:
            from ...sequential_transducer.data import vectors
            vec=vectors('train')
        if nearby:
            x=vec[old[cand[1]][slot]].astype('f8');v=vec[np.array(old[cand[1]])[nearby]].astype('f8')
            score=v@x/(np.linalg.norm(v,axis=1)*np.linalg.norm(x))
            assert (score>=.85).sum()==row[19]
        z['verified_raw_binary_competitors']+=len(B)
    write('menu-receipt.json',dict(columns=NAMES,rows=len(a),dtype='<i4',key='prior_feed_id,item_id',byte_path=str(WORK/'confirmed-menus.bin'),
         sha256=hashlib.sha256((WORK/'confirmed-menus.bin').read_bytes()).hexdigest(),all=count(np.ones(len(a),bool)),time_bands=counts,raw_replay=z))
    print(counts,z,flush=True)
if __name__=='__main__':main()
