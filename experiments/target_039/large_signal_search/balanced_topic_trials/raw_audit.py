"""Independent replay of all eligible and rejected training quartets in sampled raw displays."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import json
import numpy as np
import polars as pl

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-balanced-topic-trials')
ROOT=HERE.parents[3]
ROSTER=Path('/tmp/avito-conditional-audience/roster.parquet')
RAW=Path('/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings')
FIELDS=['item_id','item_id__embedding_idx','category_id','target','pos']
KEY=['outer','inner','winner','a1','b1','b2','a2','p0','p1','p2','p3']

def choose_source(raw,nodes):
    counter=Counter();items,ix,cats,target,position=(np.asarray(raw[name]) for name in FIELDS)
    late=position[target==1].max(initial=-1)
    keep=(items>0)&(ix>=0)&(position<late)&(position<64)
    pool=np.flatnonzero(keep);seen=set();available=[]
    for j in pool:
        item=int(items[j])
        if item not in seen:available.append(j);seen.add(item)
    counter['ambiguous_feeds']=int(len(available)!=len({position[j] for j in available}))
    if counter['ambiguous_feeds']:return [], counter
    topic=defaultdict(list)
    for j in available:
        if nodes[j]>=0:topic[int(nodes[j])].append(j)
    equal_mean=defaultdict(list)
    for code,group in topic.items():
        for j,k in combinations(sorted(group,key=position.__getitem__),2):
            if position[k]-position[j]<=16:
                equal_mean[int(position[k]+position[j])].append((j,k,code))
    matches=defaultdict(list)
    for layouts in equal_mean.values():
        for (j,k,a),(h,l,b) in combinations(layouts,2):
            if a==b:continue
            if position[j]>position[h]:j,k,h,l,a,b=h,l,j,k,b,a
            assert position[j]<position[h]<position[l]<position[k]
            priority=(int(position[k]-position[j]),int(position[j]),int(position[h]))
            matches[min(a,b),max(a,b)].append((priority,j,h,l,k,a,b))
    result=[]
    for options in matches.values():
        options.sort()
        def verdict(o):
            _,j,h,l,k,_,_=o
            return bool(target[j] or target[k]),bool(target[h] or target[l])
        o=options[0];aa,bb=verdict(o)
        counter['structural_pairs']+=1
        if len(options)>1:
            counter['multiple_quartets']+=1
            counter['tied_min_span_pairs']+=options[0][0][0]==options[1][0][0]
        if aa==bb:
            counter['dropped_before_outcomes_can_choose_another_quartet']+=any(sum(verdict(e))==1 for e in options[1:])
            continue
        priority,j,h,l,k,a,b=o
        ii=tuple(int(items[q]) for q in (j,h,l,k));pp=tuple(int(position[q]) for q in (j,h,l,k))
        assert len(set(ii))==4 and pp[0]+pp[3]==pp[1]+pp[2] and late>pp[3]
        counter['different_id_later_positive']+=int(np.any((position>pp[3])&(target>0)&~np.isin(items,ii)))
        counter['outer_winner']+=int(aa);counter['inner_winner']+=int(bb)
        result.append((a,b,int(aa),*ii,*pp))
    return sorted(result),counter

def main():
    rng=np.random.default_rng(2592165)
    trials=pl.read_parquet(WORK/'trials.parquet');ro=pl.read_parquet(ROSTER)
    pos=trials['feed_id'].unique().sort().to_numpy();neg=np.setdiff1d(ro['feed_id'].to_numpy(),pos)
    pick=np.sort(np.r_[rng.choice(pos,1700,replace=False),rng.choice(neg,500,replace=False)])
    expected={int(k[0]):v.select(KEY).rows() for k,v in trials.filter(pl.col('feed_id').is_in(pl.Series(pick).implode())).partition_by('feed_id',as_dict=True).items()}
    info=json.loads((RAW/'data.meta').read_text());vec=np.memmap(RAW/'data.memmap',np.dtype(info['dtype']),'r',shape=tuple(info['shape']))
    book=np.load(ROOT/'research/semantic_ids_20261118/codebooks.npz')['first'];base=np.sum(book*book,axis=1)
    paths=sorted(json.loads(Path('/tmp/avito-prospective-choices/inventory.json').read_text()).values())
    table=(pl.scan_parquet(paths).filter(pl.col('feed_id').is_in(pl.Series(pick).implode())).select('feed_id','user_id','timestamp',*FIELDS).collect().sort('feed_id'))
    assert np.array_equal(pick,table['feed_id'].to_numpy())
    snap=ro.filter(pl.col('feed_id').is_in(pl.Series(pick).implode())).sort('feed_id')
    assert table.select('feed_id','user_id','timestamp').equals(snap.select('feed_id','user_id','timestamp'))
    ix=table[FIELDS[1]].explode().to_numpy();valid=np.unique(ix[ix>=0])
    result=[]
    for a in range(0,len(valid),20000):
        selected=valid[a:a+20000];v=vec[selected].astype('f4');norm=np.linalg.norm(v,axis=1,keepdims=True);v/=np.maximum(norm,1e-12)
        result.extend(np.where(norm.ravel()>0,(2*v@book.T-base).argmax(1),-1).tolist())
    sid=np.asarray(result);count=Counter();bad=[]
    for r in table.iter_rows(named=True):
        idx=np.asarray(r[FIELDS[1]]);cat=np.asarray(r[FIELDS[2]]);node=np.full(len(idx),-1,np.int32)
        ok=(idx>=0)&(cat>=0)&(cat<54);ss=sid[np.searchsorted(valid,idx[ok])]
        node[ok]=np.where(ss>=0,cat[ok]*64+ss,-1)
        true,c=choose_source(r,node);count.update(c);feed=r['feed_id']
        exp=sorted(expected.get(feed,[]))
        if true!=exp:bad.append((feed,[x for x in true if x not in exp][:1],[x for x in exp if x not in true][:1]))
        count['quartets_recovered']+=len(true)
    staged=pl.read_parquet(WORK/'source/pairs.parquet')
    assert staged.select(trials.columns).sort(['doc','outer','inner']).equals(trials.sort(['doc','outer','inner']))
    binary=np.fromfile(WORK/'source/pairs.bin','i4').reshape(-1,3)
    assert np.array_equal(binary,staged.select('q','outer','inner').to_numpy())
    a=trials['outer'].to_numpy();b=trials['inner'].to_numpy();yy=trials['winner'].to_numpy()
    assert np.all(a!=b) and set(np.unique(yy))=={0,1}
    layout=np.column_stack((yy,1-yy)).ravel()
    key=np.minimum(a,b)*4096+np.maximum(a,b);_,idx=np.unique(key,return_inverse=True);mask=a<b
    dual=(np.bincount(idx,weights=mask)[idx]>0)&(np.bincount(idx,weights=~mask)[idx]>0)
    val=Path('/tmp/avito-model-plan/real_val/impressions')
    test=Path('/tmp/avito-ml-cup-2026/neural-raw/test/impressions')
    def ids(path):return pl.scan_parquet(str(path/'*.parquet')).select('user_id','timestamp').collect()
    dval,dtest=ids(val),ids(test);u=trials['user_id'].unique().to_numpy()
    p0,p1,p2,p3=(trials[c].to_numpy() for c in ['p0','p1','p2','p3'])
    discount=lambda pos:1/np.log2(pos+2)
    premium=(discount(p0)+discount(p3)-discount(p1)-discount(p2))*.5
    tensor=np.memmap(WORK/'source/duels.bin',dtype='f4',mode='r',shape=(len(staged),2,98))
    assert np.array_equal(tensor[:,0,15]*64+tensor[:,0,16],staged['outer'].to_numpy())
    assert np.array_equal(tensor[:,1,15]*64+tensor[:,1,16],staged['inner'].to_numpy())
    limits=np.unique(np.quantile(premium,[0,.25,.5,.75,1.0]))
    bins=[]
    for j,(low,high) in enumerate(zip(limits[:-1],limits[1:])):
        subset=(premium>=low)&((premium<high) if j+2<len(limits) else (premium<=high))
        bins.append(dict(rows=int(subset.sum()),discount_difference_mean=float(premium[subset].mean()),outer_wins=float(yy[subset].mean())))
    both=np.unique(idx[dual]);n1=np.bincount(idx,weights=mask);n2=np.bincount(idx,weights=~mask)
    win1=np.bincount(idx,weights=mask*yy)/np.maximum(n1,1)
    win2=np.bincount(idx,weights=(~mask)*yy)/np.maximum(n2,1)
    both_weights=2/(1/n1[both]+1/n2[both])
    out=dict(sample_seed=2592165,raw_files_scanned=len(paths),sample_feeds=len(pick),sample_with_trials=len(expected),sample_without_trials=len(pick)-len(expected),
             mismatch_feeds=len(bad),mismatches=bad[:6],independent_replay=dict(count),all_pairs=len(trials),
             all_unique_feeds=len(pos),all_unique_buyers=len(u),rows_with_outer_winning=int(yy.sum()),rows_with_inner_winning=int(len(yy)-yy.sum()),
             staged_source_rows_match_all=True,all_packed_duel_feature_topics_match_sides=True,
             contrastive_layout_weighted_outer_wins=float(np.average((win1[both]+win2[both])*.5,weights=both_weights)),
             outer_win_by_quarters_of_discount_imbalance=bins,bidirectional_binary_training_labels_unique_sums=np.unique(layout.reshape(-1,2).sum(1)).tolist(),
             pairs_with_layout_seen_in_both_directions=int(dual.sum()),common_known_val_users=len(np.intersect1d(dval['user_id'],u)),
             common_known_test_users=len(np.intersect1d(dtest['user_id'],u)),seconds_last_train_to_first_val=int(dval['timestamp'].min()-trials['timestamp'].max()),
             mean_discount_exposure_outer_minus_inner=float(premium.mean()),quartets_with_larger_mean_dcg_discount_outer=float((premium>0).mean()))
    (HERE/'raw-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
    if bad:raise AssertionError(bad[:3])
if __name__=='__main__':main()
