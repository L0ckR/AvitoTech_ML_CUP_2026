"""A CPU-only, weight-free audit of previous personal actions absent from a short current history."""
from pathlib import Path
from collections import defaultdict, Counter
import json

import numpy as np
import polars as pl

from ..stage import WORK
from ...market.graph import RAW_TRAIN, RAW_VAL, embeddings
from ...target_guided_updates.evaluate import PRIOR, FIT_END, TUNE_END


HERE=Path(__file__).resolve().parent
COLS=['user_id','timestamp','history__item_id','history__category_id','history__item_id__embedding_idx']


def unit(x):
    x=x.astype('f4')
    return x / np.linalg.norm(x,axis=1,keepdims=True).clip(1)


def dcg(y,score):
    idx=np.lexsort((y,-score))
    d=1/np.log2(np.arange(len(y))+2)
    return d@y[idx]/d[:int(y.sum())].sum()


def old_profiles():
    snapshots=defaultdict(list)
    train=pl.read_parquet(WORK/'past.parquet',columns=COLS)
    for uid,ts,ids,cats,ix in train.iter_rows():
        snapshots[uid].append((ts,np.array([ids,cats,ix],dtype='i4').T))
    out={}; pools=defaultdict(list); last={}
    for uid,records in snapshots.items():
        records.sort(key=lambda x:-x[0])
        rows=np.concatenate([x for _,x in records])
        rows=rows[(rows[:,0]>0)&(rows[:,2]>=0)]
        if not len(rows): continue
        _,pos=np.unique(rows[:,0],return_index=True)
        rows=rows[np.sort(pos)]
        out[uid]={int(c):rows[rows[:,1]==c] for c in np.unique(rows[:,1])}
        last[uid]=records[0][0]
        for c,r in out[uid].items():
            pools[c].append((len(r),last[uid],uid))
    for c,rows in pools.items(): rows.sort()
    return out,pools,last


def temporal_coverage():
    """History only. Earlier official inputs can enter the pool after their timestamp."""
    archives=defaultdict(list)
    for uid,ts,ids in pl.read_parquet(WORK/'past.parquet',columns=COLS[:3]).iter_rows():
        if uid>0:archives[uid].append((ts,set(i for i in ids if i>0),True))
    stats=defaultdict(Counter)
    for split in ('val','test'):
        rows=pl.read_parquet(WORK/(split+'.parquet'),columns=COLS[:3]+['item_id']).sort('timestamp')
        for uid,ts,ids,items in rows.iter_rows():
            tag=('old' if ts<=FIT_END else 'early' if ts<=TUNE_END else 'late') if split=='val' else (
                'public' if ts<=1790497920 else 'private')
            m=stats[tag]
            m['all_feeds']+=1
            if len(ids)<256:
                m['short_history_feeds']+=1
                now=set(ids); train=set(); other=set()
                for st,profile,train_only in archives.get(uid,()):
                    if st<ts:
                        (train if train_only else other).update(profile)
                novel=(train|other)-now
                m['new_ids_in_train_archive_feeds']+=bool(train-now)
                m['new_ids_in_any_available_archive_feeds']+=bool(novel)
                m['additional_evidence_from_earlier_official_inputs_feeds']+=bool(other-train-now)
                m['earlier_only_unique_ids_summed_across_feeds']+=len(novel)
                m['has_exact_candidate_in_any_archive']+=bool(novel.intersection(items))
            if uid>0:
                archives[uid].append((ts,set(i for i in ids if i>0),False))
    return {k:dict(v) for k,v in stats.items()}


def main():
    archives,pools,stamp=old_profiles()
    banks=[embeddings(RAW_TRAIN),embeddings(RAW_VAL)]
    with np.load(PRIOR/'prep.npz') as z: f,i,b,y=[z[k] for k in ('f','i','b','y')]
    df=pl.read_parquet(WORK/'val.parquet',columns=['feed_id',*COLS,'item_id','category_id','item_id__embedding_idx']).sort('feed_id')
    lengths=df['item_id'].list.len().to_numpy()
    start=np.r_[0,lengths.cumsum()[:-1]]
    assert np.array_equal(df['feed_id'].to_numpy(),f[start])
    rng=np.random.default_rng(202118)
    pooled={c:np.array(rows,dtype='i8') for c,rows in pools.items()}
    metrics=defaultdict(Counter); examples=defaultdict(list)
    for row,(fid,uid,ts,hid,hcat,hix,items,cat,cix) in enumerate(df.iter_rows()):
        tag='old' if ts<=FIT_END else 'early' if ts<=TUNE_END else 'late'
        m=metrics[tag]; m['feeds']+=1
        if len(hid)>=256 or uid not in archives: continue
        assert stamp[uid]<ts
        z=np.argsort(items,kind='stable')
        items,cat,cix=(np.array(a)[z] for a in (items,cat,cix))
        sl=slice(start[row],start[row]+lengths[row]); baseline=b[sl]; labels=y[sl]
        assert np.array_equal(items,i[sl])
        alpha=np.zeros((len(items),4),dtype='f4')
        vectors=unit(banks[1][np.maximum(cix,0)])
        good=cix>=0
        hid,hcat,hix=(np.asarray(x,dtype=int) for x in (hid,hcat,hix))
        ranked=np.argsort(np.argsort(-baseline,kind='stable'))
        candidates=[]; hits=np.zeros(len(items),bool)
        for c, hist in archives[uid].items():
            actual=hist[~np.isin(hist[:,0],hid)]
            if not len(actual):continue
            members=np.flatnonzero((cat==c)&good)
            if not len(members):continue
            hits[members]=np.isin(items[members],actual[:,0])
            # Exclude all candidates from all source profiles when measuring semantic transfer.
            actual=actual[~np.isin(actual[:,0],items)]
            if not len(actual):continue
            table=pooled[c]; at=np.searchsorted(table[:,0],len(actual))
            around=np.arange(max(at-100,0),min(at+100,len(table)))
            around=around[table[around,2]!=uid]
            if not len(around):continue
            dist=np.abs(np.log1p(table[around,0])-np.log1p(len(actual))) + .03*np.abs(table[around,1]-stamp[uid])/86400
            closest=around[np.argsort(dist,kind='stable')[:12]]
            if len(closest)<2:continue
            rng.shuffle(closest)
            group=[actual]
            for donor in table[closest,2]:
                borrowed=archives[int(donor)][c]
                borrowed=borrowed[~np.isin(borrowed[:,0],np.r_[items,hid])]
                if len(borrowed): group.append(borrowed)
                if len(group)==3:break
            if len(group)<3:continue
            n=min(64,*[len(a) for a in group]); cur=(hcat==c)&(hix>=0)
            cos0=(vectors[members]@unit(banks[1][hix[cur]]).T).max(1) if cur.any() else np.zeros(len(members))
            alpha[members,3]=cos0
            for k,profile in enumerate(group):
                cos=(vectors[members]@unit(banks[0][profile[:n,2]]).T).max(1)
                alpha[members,k]=np.maximum(cos-cos0,0.)
            p=members[(labels[members]>0)&~hits[members]]; neg=members[(labels[members]==0)&~hits[members]]
            if len(p) and len(neg):
                a,e=np.meshgrid(p,neg,indexing='ij')
                near=(np.abs(ranked[a]-ranked[e])<=8)&((vectors[a]*vectors[e]).sum(-1)>=.75)
                for left,right in zip(a[near],e[near]):
                    candidates.append((abs(baseline[left]-baseline[right]),min(items[left],items[right]),int(left),int(right)))
        if hits.any():
            m['exact_feeds']+=1; m['exact_rows']+=int(hits.sum());m['exact_positives']+=int(labels[hits].sum())
            best=baseline.astype(float).copy(); best[hits&(labels>0)]=100.;best[hits&(labels==0)]=-100.
            m['exact_oracle_sum']+=dcg(labels,best)-dcg(labels,baseline)
        if not np.any(alpha[:,:3]):continue
        m['eligible_semantic']+=1
        baseline_metric=dcg(labels,baseline)
        # A unit coefficient is fixed in advance. No optimization or fitting here.
        for k,name in [(0,'own'),(1,'foreign_1'),(2,'foreign_2')]:
            delta=dcg(labels,baseline+alpha[:,k])-baseline_metric
            m[name+'_delta_sum']+=delta
        if candidates:
            _,_,left,right=min(candidates)
            def correct(d):return float(d>0)+.5*(d==0)
            diag=[correct(baseline[left]-baseline[right]),*[correct(alpha[left,k]-alpha[right,k]) for k in range(4)]]
            examples[tag].append(diag)
            m['pair_own_non_tie']+=int(alpha[left,0]!=alpha[right,0])
    out={}
    for tag,m in metrics.items():
        v=np.asarray(examples[tag])
        out[tag]={'counts':{k:int(s) for k,s in m.items() if not k.endswith('_sum')},'pairs':len(v),
                  'pair_accuracy':dict(zip(['incumbent','own','sham1','sham2','current'],v.mean(0))),
                  'all_feed_full_ndcg_change':{k[:-4]:s/m['feeds'] for k,s in m.items() if k.endswith('_sum')}}
    out['coverage']=temporal_coverage()
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
