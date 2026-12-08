"""Assemble one production choice per feed and all candidates of the official randomized validation."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from ..market.graph import RAW_TRAIN, RAW_VAL, ROSTER, embeddings

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-choice-expert')
SEED = 49257
HISTORY = 32
WIDTH = 8
KEY = 'feed_id'
ITEM = 'item_id'
RAW = [f'f{i}' for i in range(1,6)]
HIST = ['history__item_id', 'history__item_id__embedding_idx', 'history__category_id',
        'history__event_type', 'history__event_source']
CAND = [ITEM,'item_id__embedding_idx','category_id','target',*RAW]
IDENT = [KEY,'user_id','timestamp','user_embedding']


def write(path, arrays):
    temp=path.with_suffix('.partial.npz')
    np.savez(temp,**arrays)
    temp.replace(path)


def meta_arrays(df):
    ans={dst:df[src].to_numpy().astype(np.int32,copy=False) for src,dst in
         [(KEY,'feed'),('user_id','uid'),('timestamp','timestamp')]}
    assert (df['user_embedding'].list.len()==128).all()
    ans['user']=df['user_embedding'].explode().to_numpy().reshape(len(df),128).astype(np.int8,copy=False)
    hs=df.select(KEY,*HIST).explode(HIST).filter(pl.col(HIST[0])>0)
    # Stable input order within lists is newest first. Retain the first event for a repeated listing.
    hs=(hs.unique([KEY,HIST[0]],maintain_order=True,keep='first')
        .group_by(KEY,maintain_order=True).head(HISTORY)
        .with_columns((pl.col(KEY).cum_count().over(KEY)-1).alias('column')))
    rid=np.searchsorted(ans['feed'],hs[KEY].to_numpy())
    col=hs['column'].to_numpy()
    for name,dst,dtype in zip(HIST[1:],['hist_idx','hcat','htype','hsource'],[np.int32,np.int8,np.int8,np.int8]):
        x=np.full((len(df),HISTORY),-1,dtype)
        x[rid,col]=hs[name].to_numpy()
        ans[dst]=x
    return ans


def sample(rows, rng):
    # In the rare case of a single unique negative ID, pick a positive that permits a real distinct negative.
    neg=rows.filter(pl.col('target')==0)
    eligible=neg.group_by(KEY).agg(pl.col(ITEM).n_unique().alias('nneg'),pl.col(ITEM).first().alias('neg_id'))
    pos=rows.filter(pl.col('target')==1).join(eligible,on=KEY).filter((pl.col('nneg')>1)|(pl.col(ITEM)!=pl.col('neg_id')))
    pos=(pos.with_columns(pl.Series('choose',rng.random(len(pos)))).sort(KEY,'choose')
         .unique(KEY,keep='first',maintain_order=True).select(rows.columns))
    pool=neg.join(pos.select(KEY,pl.col(ITEM).alias('positive'),pl.col('pos').alias('positive_slot')),on=KEY)
    pool=(pool.filter(pl.col(ITEM)!=pl.col('positive'))
          .with_columns((pl.col('pos').cast(pl.Int32)-pl.col('positive_slot')).abs().alias('distance')))
    pool=pool.with_columns(pl.Series('tie',rng.random(len(pool))))
    near=(pool.sort('distance','tie').unique([KEY,ITEM],keep='first',maintain_order=True)
          .group_by(KEY,maintain_order=True).head(3))
    leftover=pool.join(near.select(KEY,ITEM),on=[KEY,ITEM],how='anti')
    # Choose the occurrence first, then draw uniformly over distinct negative listing IDs.
    leftover=leftover.sort('tie').unique([KEY,ITEM],keep='first',maintain_order=True).sort(KEY,ITEM)
    other=(leftover.with_columns(pl.Series('choose',rng.random(len(leftover)))).sort('choose')
           .group_by(KEY,maintain_order=True).head(WIDTH-4))
    selected=pl.concat([pos.with_columns(pl.lit(0).alias('arm')),
                         near.select(rows.columns).with_columns(pl.lit(1).alias('arm')),
                         other.select(rows.columns).with_columns(pl.lit(2).alias('arm'))]).sort(KEY,'arm',maintain_order=True)
    selected=selected.with_columns((pl.col(KEY).cum_count().over(KEY)-1).alias('j'))
    assert selected.select(pl.struct(KEY,ITEM).n_unique()).item()==len(selected)
    assert selected.filter((pl.col('j')==0)!=(pl.col('target')==1)).is_empty()
    assert selected['j'].max()<WIDTH
    return pos[KEY],selected


def shard(args):
    path, seed, known = args
    before=pl.read_parquet(path,columns=IDENT+HIST+CAND+['pos'])
    df=before.filter(~pl.col('user_id').is_in(known.implode())).sort(KEY)
    obs=df.select(KEY,*CAND,'pos').explode(CAND+['pos'])
    if obs.null_count().sum_horizontal().item() or not obs['target'].is_in([0,1]).all():
        raise ValueError(f'Malformed candidate values in {path}')
    ids,picked=sample(obs,np.random.default_rng(seed))
    take=df.filter(pl.col(KEY).is_in(ids.implode()))
    out=meta_arrays(take)
    out['maxpos']=take['pos'].list.max().to_numpy().astype(np.int16)
    n=len(take)
    i=np.searchsorted(out['feed'],picked[KEY].to_numpy())
    j=picked['j'].to_numpy()
    for src,dst,dtype,fill in [('item_id__embedding_idx','cand_idx',np.int32,-1),('category_id','cat',np.int8,-1),
                               ('pos','slot',np.int16,-1),('target','target',np.int8,0)]:
        out[dst]=np.full((n,WIDTH),fill,dtype=dtype)
        out[dst][i,j]=picked[src].to_numpy()
    out['mask']=np.zeros((n,WIDTH),dtype=bool)
    out['mask'][i,j]=True
    out['raw']=np.zeros((n,WIDTH,len(RAW)),dtype=np.float16)
    out['raw'][i,j]=picked.select(RAW).to_numpy()
    assert (out['target'].sum(1)==1).all() and (out['mask'].sum(1)>=2).all()
    assert np.all(out['target'][:,0]==1) and np.all(out['slot']<=out['maxpos'][:,None])
    eligible=obs.group_by(KEY).agg(pl.col('target').min().alias('min'),pl.col('target').max().alias('max'))
    both=eligible.filter(pl.col('min')!=pl.col('max')).height
    audit={'feeds_read':len(before),'official_buyers_excluded':len(before)-len(df),'no_positive_or_negative':len(df)-both,
           'only_same_id_choices':both-len(take), 'kept':len(take), 'hard_negatives':int((picked['arm']==1).sum()),
           'uniform_negatives':int((picked['arm']==2).sum()),'sampled_item_0':int((picked[ITEM]==0).sum()),
           'all_source_candidates_after_user_exclusions':len(obs)}
    return out,audit


def summarize(out,root):
    f=out['feed']
    assert np.unique(f).size==len(f)
    limit=len(embeddings(root))
    for k in ['hist_idx','cand_idx']:
        assert out[k].min()>=-1 and out[k].max()<limit
    t=out['timestamp']
    d=lambda ts:datetime.fromtimestamp(int(ts),timezone.utc).isoformat()
    return {'feeds':len(f),'first_utc':d(t.min()),'last_utc':d(t.max()),
            'anonymous_feeds':int((out['uid']==0).sum()),'known_users':int(len(np.unique(out['uid'][out['uid']>0]))),
            'embedding_rows':limit, 'history_events':int((out['hcat']>=0).sum()),
            'history_missing_vector_events':int(((out['hcat']>=0)&(out['hist_idx']<0)).sum()),
            'candidate_missing_vectors':int(((out['cand_idx']<0)&out.get('mask',True)).sum())}


def validation(root=RAW_VAL, labeled=True):
    candidates=[c for c in CAND if labeled or c!='target']
    df=pl.read_parquet(sorted((root/'impressions').glob('*.parquet')),columns=IDENT+HIST+candidates).sort(KEY)
    out=meta_arrays(df)
    obs=df.select(KEY,*candidates).explode(candidates).sort(KEY,ITEM)
    assert obs.select(pl.struct(KEY,ITEM).n_unique()).item()==len(obs)
    ns=df['item_id'].list.len().to_numpy()
    out['offset']=np.r_[0,np.cumsum(ns,dtype=np.int64)]
    out['raw']=obs.select(RAW).to_numpy().astype(np.float16)
    for src,dst,dtype in [('item_id__embedding_idx','cand_idx',np.int32),('category_id','cat',np.int8),
                          (ITEM,'item',np.int32),('target','target',np.int8)]:
        if src in obs:
            out[dst]=obs[src].to_numpy().astype(dtype,copy=False)
    assert np.array_equal(np.repeat(out['feed'],ns),obs[KEY].to_numpy())
    return out


def main():
    WORK.mkdir(exist_ok=True)
    val=validation()
    with np.load('/tmp/avito-factor-signatures/official_eval.npz') as reference:
        for c,k in [('item','item'),('target','y')]:
            np.testing.assert_array_equal(val[c],reference[k])
        np.testing.assert_array_equal(np.repeat(val['feed'],np.diff(val['offset'])),reference['feed'])
    write(WORK/'val.npz',val)
    known=pl.Series('known',np.unique(val['uid'][val['uid']>0]))
    files=sorted(json.loads(ROSTER.read_text()).values(),key=lambda p:Path(p).name)
    assert len(files)==len(set(map(lambda p:Path(p).name,files)))==128
    seed=np.random.SeedSequence(SEED).spawn(len(files))
    parts=[]
    audit={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j,(out,counts) in enumerate(pool.map(shard,zip(files,seed,[known]*len(files)))):
            parts.append(out)
            for k,v in counts.items():
                audit[k]=audit.get(k,0)+v
            if (j+1)%16==0: print('Assembled',j+1,'of',len(files),'shards',flush=True)
    train={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order=np.argsort(train['feed'])
    train={k:v[order] for k,v in train.items()}
    del parts
    assert train['timestamp'].max()<val['timestamp'].min()
    assert not np.isin(train['uid'],known.to_numpy()).any()
    # Feed IDs are split-specific; only users and chronology establish independence across splits.
    assert np.isfinite(train['raw']).all() and np.isfinite(val['raw']).all()
    counts=train['mask'].sum(1)
    audit.update(summarize(train,RAW_TRAIN))
    audit.update({'seed':SEED,'shards':len(files),'sampled_candidates':int(counts.sum()),
                 'padded_choice_sets':int((counts<WIDTH).sum()),'complete_choice_sets':int((counts==WIDTH).sum()),
                 'known_val_user_overlap':0,'positive_first':bool(train['target'][:,0].all())})
    val_summary=summarize(val,RAW_VAL)
    val_summary.update({'raw_candidates':len(val['item']),'positive_candidates':int(val['target'].sum()),
                        'official_key_and_label_replay':'all rows match'})
    write(WORK/'train.npz',train)
    report={'train':audit,'val':val_summary,'train_file':str(WORK/'train.npz'),'val_file':str(WORK/'val.npz')}
    (HERE/'data_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
