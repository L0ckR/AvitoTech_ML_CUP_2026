"""Construct prospective preferences using features from before the observed future action."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import polars as pl
from .stage import WORK,EXISTING
from ..market.graph import RAW_VAL
from ..organic_choices.data import H,CUT
from ..choice_expert.data import meta_arrays,write
from experiments.target_039.retrieval.action_coverage.collect import anchored_prefix,history

HERE=Path(__file__).resolve().parent
ITEMS=['item_id','category_id','pos','target','item_id__embedding_idx']


def roster(files):
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id','timestamp').collect()
    users=val.filter(pl.col('user_id')>0)['user_id'].unique()
    t=pl.scan_parquet(files).select('feed_id','user_id','timestamp').collect()
    assert t['timestamp'].max()<val['timestamp'].min() and t['feed_id'].n_unique()==len(t)
    t=(t.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(users.implode()))
        .with_columns(pl.len().over('user_id','timestamp').alias('duplicates')).sort('user_id','timestamp','feed_id'))
    pairs=(t.with_columns(*(pl.col(k).shift(-1).over('user_id').alias('next_'+k) for k in ('feed_id','timestamp','duplicates')))
           .filter((pl.col('duplicates')==1)&(pl.col('next_duplicates')==1))
           .with_columns((pl.col('next_timestamp')-pl.col('timestamp')).alias('gap'))
           .filter(pl.col('gap').is_between(1,72*3600)&((pl.col('timestamp')>=CUT)==(pl.col('next_timestamp')>=CUT)))
           .sort('user_id','gap','timestamp').unique('user_id',keep='first',maintain_order=True).sort('feed_id'))
    return pairs,users


def get_snapshots(files,pairs,work):
    older=pairs['feed_id'];later=pairs['next_feed_id']
    for mask,cols,slug in [(older,['feed_id','timestamp','user_id','user_embedding',*ITEMS,*H],'earlier'),
                           (later,['feed_id',*H],'later')]:
        (pl.scan_parquet(files).select(cols).filter(pl.col('feed_id').is_in(mask.implode()))
         .sink_parquet(work/(slug+'.parquet')))


def extract(pairs,work):
    late=pl.read_parquet(work/'later.parquet')
    late_cols=[H[i] for i in (0,3,4,2,1)]
    joined=(pairs.select('feed_id','next_feed_id','next_timestamp')
            .join(late.rename({'feed_id':'next_feed_id',**{k:'next_'+k for k in late_cols}}),on='next_feed_id',validate='1:1'))
    early=pl.read_parquet(work/'earlier.parquet')
    joined=early.select('feed_id','timestamp','user_id',*ITEMS,*[H[i] for i in (0,3,4)]).join(joined,on='feed_id',validate='1:1')
    del early,late
    records=[]; totals=Counter();rng=np.random.default_rng(263759)
    for r in joined.sort('feed_id').iter_rows(named=True,buffer_size=128):
        old=history(r); sid,sty,ssr,scat,sidx=(r['next_'+k] for k in late_cols)
        after=tuple(zip(sid,sty,ssr))
        pre=anchored_prefix(old,after)
        if pre is None:continue
        totals['aligned_pairs']+=1
        if not pre: continue
        old_items=set(r[H[0]]);shown=set(r['item_id']); seen=set(); positives=[]
        for depth in range(len(pre)-1,-1,-1):
            it,kind,src=pre[depth]
            if it<=0 or it in seen or it in old_items: continue
            seen.add(it)
            if kind==1 and src==1 and it not in shown and scat[depth]>0 and sidx[depth]>=0:
                positives.append((it,scat[depth],sidx[depth],len(pre)-1-depth))
        totals['distinct_future_actions']+=len(seen)
        totals['outside_slate_source1_type1']+=len(positives)
        iv,cat,pos,target,idx=(r[k] for k in ITEMS)
        visible=max((p for p,label in zip(pos,target) if label==1),default=-1)
        now=defaultdict(list);negs=defaultdict(dict)
        ban={it for it,y in zip(iv,target) if y==1}|old_items|seen
        for it,c,p,y,v in zip(iv,cat,pos,target,idx):
            if it<=0 or v<0 or c<=0:continue
            if y==1: now[c].append((it,v))
            elif p<=visible and it not in ban: negs[c][it]=v
        for it,c,vi,elapsed_events in positives:
            if not now[c] or len(negs[c])<2: continue
            nitems=list(negs[c])
            take=rng.choice(len(nitems),min(6,len(nitems)),replace=False)
            neg=[negs[c][nitems[q]] for q in take]
            cur,cur_idx=now[c][int(rng.integers(len(now[c])))]
            if vi in neg or cur_idx in neg or vi==cur_idx:continue
            records.append((r['feed_id'],r['timestamp'],r['next_timestamp'],r['user_id'],it,c,vi,elapsed_events,cur,cur_idx,
                            *neg,*([-1]*(6-len(neg)))))
            totals['category_and_negatives_matched']+=1
    names=['feed','ts','next_ts','uid','future','cat','observed_idx','elapsed_events','now','now_idx',*[f'n{i}' for i in range(6)]]
    observations=pl.DataFrame(records,schema={k:pl.Int32 for k in names},orient='row')
    observations.write_parquet(work/'potential.parquet')
    return observations,dict(totals)


def inventory(files,users,obs):
    ids=obs['future'].unique(); parts=[]
    for i,path in enumerate(files):
        q=(pl.scan_parquet(path).select('user_id','timestamp','item_id','item_id__embedding_idx')
          .filter(~pl.col('user_id').is_in(users.implode())).explode('item_id','item_id__embedding_idx')
          .filter(pl.col('item_id').is_in(ids.implode())&(pl.col('item_id__embedding_idx')>=0))
          .select(pl.col('item_id').alias('future'),'timestamp','item_id__embedding_idx')
          .sort('future','timestamp','item_id__embedding_idx').unique('future',keep='first',maintain_order=True).collect())
        parts.append(q)
        if (i+1)%128==0: print('Scanned catalogue',i+1,flush=True)
    return pl.concat(parts).sort('future','timestamp','item_id__embedding_idx').unique('future',keep='first',maintain_order=True)


def pair_key(owner,value):
    return (np.asarray(owner,dtype=np.uint64)<<np.uint64(32))|np.asarray(value,dtype=np.uint32).astype(np.uint64)


def forbidden_indices(pairs,work,x):
    wanted=x['item_id__embedding_idx'].unique()
    feeds=x.select(pl.col('feed').alias('feed_id')).unique().sort('feed_id').with_row_index('owner')
    late=feeds.join(pairs.select('feed_id','next_feed_id'),on='feed_id',validate='1:1').select('owner',pl.col('next_feed_id').alias('feed_id'))
    def collect(slug,mapping,col):
        z=(pl.scan_parquet(work/(slug+'.parquet')).select('feed_id',col).join(mapping.lazy(),on='feed_id')
           .explode(col).filter(pl.col(col).is_in(wanted.implode())).select('owner',col).collect())
        return pair_key(z['owner'].to_numpy(),z[col].to_numpy())
    past=np.unique(np.concatenate([collect('earlier',feeds,k) for k in ('item_id__embedding_idx',H[1])]))
    all_seen=np.union1d(past,collect('later',late,H[1]))
    # Use item IDs as well, even if a previous occurrence has a missing embedding index.
    wanted=x['future'].unique()
    seen_ids=np.unique(np.concatenate([collect(slug,mapping,k) for slug,mapping,k in
                        [('earlier',feeds,'item_id'),('earlier',feeds,H[0]),('later',late,H[0])]]))
    return feeds, past, all_seen, seen_ids


def contains(ordered,keys):
    where=np.searchsorted(ordered,keys)
    return (where<len(ordered))&(ordered[where.clip(max=len(ordered)-1)]==keys) if len(ordered) else np.zeros(len(keys),bool)


def pack(obs,market,work,pairs):
    x=(obs.join(market,on='future',how='inner',validate='m:1')
       .filter((pl.col('timestamp')<pl.col('ts'))&(pl.col('observed_idx')==pl.col('item_id__embedding_idx'))))
    feed_map,past,all_seen,seen_ids=forbidden_indices(pairs,work,x)
    x=x.join(feed_map.rename({'feed_id':'feed'}),on='feed').sort('feed','elapsed_events')
    alias=contains(past,pair_key(x['owner'].to_numpy(),x['item_id__embedding_idx'].to_numpy()))
    x=(x.filter(pl.Series(~alias)).with_columns(pl.col('feed').cum_count().over('feed').alias('event'))
       .filter(pl.col('event')<=4).sort('feed','event'))
    d={k:x[k].to_numpy() for k in ('feed','uid','ts','next_ts','cat','now_idx')}
    d['future_idx']=x['item_id__embedding_idx'].to_numpy(); d['negative_idx']=x.select([f'n{i}' for i in range(6)]).to_numpy()
    observed_ids=x['future'].to_numpy();owner=x['owner'].to_numpy()
    # Use another buyer from the same partition, category and two-day snapshot bucket for the placebo.
    # Further match on the chronological occurrence number to keep the marginal distribution close.
    held=d['ts']>=CUT; prior=pl.Series(held).cast(pl.Int8).alias('held')
    cells=x.select('cat',(pl.col('ts')//172800).alias('day')).with_columns(prior).with_row_index('row')
    rng=np.random.default_rng(842217);donor=np.full(len(x),-1,'i4')
    for block in cells.partition_by('cat','day','held',maintain_order=False):
        group=block['row'].to_numpy()
        if len(group)<2:continue
        unresolved=group
        for _ in range(24):
            proposed=rng.choice(group,len(unresolved),replace=True)
            cand=d['future_idx'][proposed]; own=d['future_idx'][unresolved]
            ok=(d['uid'][proposed]!=d['uid'][unresolved])&(cand!=own)&(cand!=d['now_idx'][unresolved])
            ok &= ~(d['negative_idx'][unresolved]==cand[:,None]).any(1)
            ok &= ~contains(all_seen,pair_key(owner[unresolved],cand))
            ok &= ~contains(seen_ids,pair_key(owner[unresolved],observed_ids[proposed]))
            # A donor item must also have been available strictly before THIS user's snapshot.
            ok &= x['timestamp'].to_numpy()[proposed]<d['ts'][unresolved]
            donor[unresolved[ok]]=proposed[ok]; unresolved=unresolved[~ok]
            if not len(unresolved):break
    valid=donor>=0
    d['shuffled_idx']=d['future_idx'][donor.clip(0)]
    d['future_id']=observed_ids;d['now_id']=x['now'].to_numpy()
    d['donor_id']=observed_ids[donor.clip(0)];d['donor_uid']=d['uid'][donor.clip(0)]
    d['elapsed_events']=x['elapsed_events'].to_numpy()
    d={k:v[valid] for k,v in d.items()}; d['held']=held[valid]
    ids,counts=np.unique(d['feed'],return_counts=True); d['weight']=(1./counts[np.searchsorted(ids,d['feed'])]).astype('f4')
    p=pl.read_parquet(work/'earlier.parquet',columns=['feed_id','timestamp','user_id','user_embedding',*H]).filter(pl.col('feed_id').is_in(pl.Series(ids).implode())).sort('feed_id')
    chunks=[]
    for i in range(0,len(p),4096):chunks.append(meta_arrays(p.slice(i,4096)))
    profiles={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    ix=np.searchsorted(profiles['feed'],d['feed'])
    assert np.array_equal(profiles['feed'][ix],d['feed']) and np.array_equal(profiles['uid'][ix],d['uid'])
    for key in ('user','hist_idx','hcat','htype','hsource'):d[key]=profiles[key][ix]
    assert not np.intersect1d(d['uid'][d['held']],d['uid'][~d['held']]).size
    assert ((d['ts']<CUT)==(d['next_ts']<CUT)).all() and (d['next_ts']>d['ts']).all()
    assert ((d['negative_idx']>=0).sum(1)>=2).all()
    write(work/'train.npz',d)
    return dict(excluded_target_aliases=int(alias.sum()),available_before_and_first_four=len(x),rows=len(ix),feeds=len(ids),fit=int((~d['held']).sum()),
                held=int(d['held'].sum()),fit_users=int(np.unique(d['uid'][~d['held']]).size),held_users=int(np.unique(d['uid'][d['held']]).size),
                median_negatives=float(np.median((d['negative_idx']>=0).sum(1))),weight_per_feed=float(d['weight'].sum()/len(ids)))


def main(small):
    work=WORK/'pilot128' if small else WORK
    work.mkdir(exist_ok=True,parents=True)
    files=list(json.loads((EXISTING if small else WORK/'inventory.json').read_text()).values())
    pairs,users=roster(files)
    print('Pairs',len(pairs),flush=True)
    get_snapshots(files,pairs,work)
    obs,count=extract(pairs,work);print('Extracted',len(obs),count,flush=True)
    market=inventory(files,users,obs)
    market.write_parquet(work/'catalogue-first-seen.parquet')
    result=pack(obs,market,work,pairs)
    audit=dict(shards=len(files),unique_consecutive_pairs=len(pairs),**count,**result)
    (HERE/f'sample-{len(files)}.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--pilot128',action='store_true')
    main(cli.parse_args().pilot128)
