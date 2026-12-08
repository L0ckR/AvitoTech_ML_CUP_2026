"""Build exposed same-category hard triplets using exact f1 equalities, with an item-cold temporal holdout."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...market.graph import RAW_TRAIN,RAW_VAL,ROSTER,embeddings
from ...recovered_query.model import lookup

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-f1-metric')
CUT=1789430400
LOW,HIGH=np.float32(1/56),np.float32(55/56)


def main():
    WORK.mkdir(exist_ok=True)
    files=list(json.loads(ROSTER.read_text()).values())
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    source=pl.scan_parquet(files).select('feed_id','user_id','timestamp').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(val.implode()))
    h=pl.col('user_id').hash(seed=3311)%5
    selected=(source.filter(((h!=0)&(pl.col('timestamp')<CUT))|((h==0)&(pl.col('timestamp')>CUT+86400)))
       .sort('timestamp','feed_id').unique('user_id',keep='first').collect())
    allowed=selected['feed_id']; matrix=embeddings(RAW_TRAIN); rng=np.random.default_rng(82162)
    rows={'train':[],'test':[]}
    # Statistical classes for matching are constructed only from fields already on the historical slate.
    for part,path in enumerate(files):
        raw=(pl.scan_parquet(path).filter(pl.col('feed_id').is_in(allowed.implode())).select(
             'feed_id','user_id','timestamp','item_id','item_id__embedding_idx','category_id','f1','f2','f3').collect())
        for row in raw.iter_rows(named=True):
            split='train' if row['timestamp']<CUT else 'test'
            if len(rows[split])>=(140000 if split=='train' else 42000):continue
            v=np.asarray(row['f1'],np.float32);good=(v>LOW)&(v<HIGH)
            if np.count_nonzero(good)<3:continue
            _,grp,n=np.unique(v,return_inverse=True,return_counts=True)
            if not np.any(good&(n[grp]>=2)):continue
            it=np.asarray(row['item_id'],int);ix=np.asarray(row['item_id__embedding_idx'],int);cat=np.asarray(row['category_id']);f2=np.asarray(row['f2'],np.float32);f3=np.asarray(row['f3'],np.float32)
            good&=(ix>=0)&(it>0)
            candidates=rng.permutation(np.flatnonzero(good&(n[grp]>=2)))
            q=None;used=set();keep=0
            for a in candidates:
                if keep>=3:break
                if grp[a] in used:continue
                positive=np.flatnonzero(good&(grp==grp[a])&(it!=it[a])&(cat==cat[a])&(f3==f3[a]))
                if not len(positive):continue
                # Prefer a genuine positive whose f2 differs to avoid learning the f2 dictionary.
                cross=rng.permutation(positive[f2[positive]!=f2[a]])
                same=rng.permutation(positive[f2[positive]==f2[a]])
                for b in np.r_[cross[:2],same[:2]]:
                    # Both alternatives share category, f3 and the exact f2 of B.
                    neg=np.flatnonzero(good&(grp!=grp[a])&(f2==f2[b])&(f3==f3[b])&(cat==cat[b]))
                    if not len(neg):continue
                    if q is None:q=lookup(matrix,ix)
                    sc=q@q[a];diff=np.abs(sc[neg]-sc[b])
                    m=neg[np.argmin(diff)]
                    if abs(sc[m]-sc[b])>.05:continue
                    k=neg[np.argmax(sc[neg])]
                    rows[split].append((row['feed_id'],row['user_id'],row['timestamp'],it[a],it[b],it[m],it[k],ix[a],ix[b],ix[m],ix[k],int(f2[a]!=f2[b]),cat[a],float(sc[b]-sc[m])))
                    used.add(grp[a]);keep+=1;break
        if len(rows['train'])>=140000 and len(rows['test'])>=42000: break
    train,test=np.array(rows['train']),np.array(rows['test'])
    training_ids=np.unique(train[:,3:7].astype('i8'))
    mask=~np.isin(test[:,3:7].astype('i8'),training_ids).any(1)
    test_cold=test[mask]
    assert train[:,2].max()+86400<test_cold[:,2].min() and np.intersect1d(train[:,1],test[:,1]).size==0
    assert not np.intersect1d(train[:,3:7],test_cold[:,3:7]).size
    idx=np.unique(np.r_[train[:,7:11].ravel(),test_cold[:,7:11].ravel()]).astype(int)
    vec=lookup(matrix,idx)
    np.savez(WORK/'data.npz',vec=vec,train=np.searchsorted(idx,train[:,7:11]).astype('i4'),test=np.searchsorted(idx,test_cold[:,7:11]).astype('i4'),
             train_user=train[:,1].astype('i4'),test_user=test_cold[:,1].astype('i4'),test_cross=test_cold[:,11].astype(bool),
             train_cross=train[:,11].astype(bool),test_feed=test_cold[:,0].astype('i4'),test_category=test_cold[:,12].astype('i4'))
    record=dict(parts=part+1,available=len(files),selected_buyers=len(selected),train_triples=len(train),train_buyers=len(np.unique(train[:,1])),
                train_unique_ids=len(training_ids),held_before_cold=len(test),cold_held=len(test_cold),cold_held_buyers=len(np.unique(test_cold[:,1])),
                train_cross_f2=float(train[:,11].mean()),cold_held_cross_f2=float(test_cold[:,11].mean()),
                train_last=int(train[:,2].max()),held_first=int(test_cold[:,2].min()),raw_cosine_matched_abs_gap=float(np.abs(test_cold[:,13]).mean()))
    (HERE/'coverage.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)

if __name__=='__main__':main()
