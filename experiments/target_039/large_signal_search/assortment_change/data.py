"""One observed change in the offered assortment per source buyer, with a contemporaneous donor."""
import json
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from ..episode_return.train import Codebook,TRAIN,VAL,BOOK
from ..organic_choices.data import CUT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-assortment-change')
STAGE=WORK/'stage'
INVENTORY=Path('/tmp/avito-prospective-choices/inventory.json')
MAPPING=Path('/tmp/avito-episode-return/candidates.parquet')
ID=['feed_id','user_id','timestamp']
LIST=['item_id','category_id','item_id__embedding_idx','pos','target']
CAT='category'
TIME_CALIPER=6*3600


def save(frame,path):
    temp=path.with_suffix('.partial')
    frame.write_parquet(temp,compression='zstd');temp.replace(path)


def roster(files):
    val=pl.scan_parquet(str(VAL/'impressions/*.parquet')).select(ID).collect()
    src=pl.scan_parquet(files).select(ID).collect()
    assert len(src)==src['feed_id'].n_unique() and src['timestamp'].max()<val['timestamp'].min()
    assert not len(src.select('feed_id').join(val.select('feed_id'),on='feed_id',how='inner'))
    official=val.filter(pl.col('user_id')>0)['user_id'].unique()
    nt=pl.len().over('user_id','timestamp')
    src=(src.filter(pl.col('user_id')>0).with_columns(nt.alias('same_time')).sort('user_id','timestamp','feed_id'))
    train=src.filter(~pl.col('user_id').is_in(official.implode()))
    key=['feed_id','timestamp','same_time']
    transitions=(train.with_columns(*(pl.col(k).shift(1).over('user_id').alias('prior_'+k.removesuffix('_id')) for k in key))
        .filter((pl.col('same_time')==1)&(pl.col('prior_same_time')==1)&(pl.col('timestamp')>pl.col('prior_timestamp'))
               &((pl.col('timestamp')>=CUT)==(pl.col('prior_timestamp')>=CUT)))
        .unique('user_id',keep='first',maintain_order=True).select(*ID,'prior_feed','prior_timestamp').sort('feed_id'))
    # Require the latest train timestamp to be unambiguous. Never substitute an older source for an ambiguous latest slate.
    val_prior=(src.filter(pl.col('user_id').is_in(official.implode())).unique('user_id',keep='last',maintain_order=True)
        .filter(pl.col('same_time')==1).select('user_id',pl.col('feed_id').alias('prior_feed'),pl.col('timestamp').alias('prior_timestamp')))
    valid=(val.with_columns(nt.alias('same_time')).filter((pl.col('same_time')==1)&(pl.col('user_id')>0))
           .join(val_prior,on='user_id',validate='m:1').select(*ID,'prior_feed','prior_timestamp').sort('feed_id'))
    assert valid.select((pl.col('prior_timestamp')<pl.col('timestamp')).all()).item()
    assert not set(transitions['user_id']).intersection(official)
    # Every strictly earlier train impression is included in the exact item repeat exclusion.
    ends=(pl.concat([transitions.select('user_id','timestamp'),valid.select('user_id','timestamp')])
          .group_by('user_id').agg(pl.col('timestamp').min().alias('cutoff')))
    seen=src.join(ends,on='user_id').filter(pl.col('timestamp')<pl.col('cutoff')).select('feed_id','user_id')
    stats={'all_source_shards':len(files),'all_train_snapshots':pl.scan_parquet(files).select(pl.len()).collect().item(),
          'source_pairs_before_matching':len(transitions),'val_feeds_total':len(val),'val_known':val.filter(pl.col('user_id')>0).height,
          'val_prior_before_ties':val.filter((pl.col('user_id')>0)&pl.col('user_id').is_in(src['user_id'].unique().implode())).height,
          'val_prior_unambiguous':len(valid),'strictly_earlier_train_snapshots_for_repeat_exclusion':len(seen)}
    return transitions,valid,seen,stats


def stage(files,src,val,seen):
    for k in ('seen','current','prior','prior-cat','prior-meta'):(STAGE/k).mkdir(parents=True,exist_ok=True)
    ss=src['feed_id'].implode(); pp=pl.concat([src['prior_feed'],val['prior_feed']]).unique().implode()
    show=seen['feed_id'].implode()
    every=pl.concat([src['feed_id'],seen['feed_id']]).unique().implode()
    book=Codebook(TRAIN)
    for j,f in enumerate(files):
        key=f'{j:03}.parquet'
        if (STAGE/'prior-meta'/key).exists():continue
        raw=(pl.scan_parquet(f).select(*ID,*LIST).filter(pl.col('feed_id').is_in(every)).collect())
        old=(raw.filter(pl.col('feed_id').is_in(show)).select('user_id','item_id').explode('item_id')
             .filter(pl.col('item_id')>0).unique())
        save(old,STAGE/'seen'/key)
        flat=(raw.filter(pl.col('feed_id').is_in(ss)|pl.col('feed_id').is_in(pp)).select(*ID,*LIST).explode(LIST))
        max_slot=flat.group_by('feed_id').agg(pl.col('pos').max().alias('end'))
        flat=flat.filter((pl.col('item_id')>0)&pl.col('item_id').is_not_null()).sort('pos')
        # Only the lowest recorded slot defines the representation and exposure weight for a repeated listing in one slate.
        clean=(flat.group_by('feed_id','item_id',maintain_order=True).agg(pl.first('user_id','pos','category_id','item_id__embedding_idx'),
                                                                        pl.col('target').max().alias('y'))
               .rename({'category_id':CAT}))
        clean=clean.with_columns(pl.Series('node',book.nodes(clean['item_id__embedding_idx'],clean[CAT]))).drop('item_id__embedding_idx')
        current=(clean.filter(pl.col('feed_id').is_in(ss)).join(max_slot,on='feed_id').with_columns(
             ((1.0/(1+pl.col('pos').clip(0,150)/4).sqrt()) + ((pl.col('end')-pl.col('pos'))<=1).cast(pl.Float64)).alias('exposure'))
             .drop('end'))
        save(current,STAGE/'current'/key)
        past=clean.filter(pl.col('feed_id').is_in(pp)).drop('pos','y')
        topics=(past.filter(pl.col('node')>=0).group_by('feed_id','node').len('n'))
        cats=past.group_by('feed_id',CAT).len('n')
        meta=past.group_by('feed_id').agg(pl.len().alias('n'),pl.col('user_id').first())
        top=(topics.sort(['feed_id','n','node'],descending=[False,True,False]).group_by('feed_id',maintain_order=True)
             .agg(pl.col('node').first().alias('dom_node'),pl.len().alias('topics')))
        cat=cats.sort(['feed_id','n',CAT],descending=[False,True,False]).group_by('feed_id',maintain_order=True).agg(pl.col(CAT).first().alias('dom_cat'))
        meta=(meta.join(top,on='feed_id',how='left').join(cat,on='feed_id',how='left')
              .with_columns(pl.col('topics').fill_null(0),pl.col('dom_node').fill_null(-1)))
        save(topics,STAGE/'prior'/key);save(cats,STAGE/'prior-cat'/key);save(meta,STAGE/'prior-meta'/key)
        if (j+1)%64==0:print('quantized through raw shard',j+1,flush=True)


def donor_map(src,val,meta):
    own=meta.rename({'feed_id':'prior_feed'}).select('prior_feed','n','topics','dom_cat','dom_node')
    source=src.join(own,on='prior_feed',validate='1:1')
    evals=val.join(own,on='prior_feed',validate='m:1')
    pool=source.sort('prior_timestamp','prior_feed')
    pred=[]
    buckets=np.array([10,20,35,50,80,120,180,250],dtype=int)
    def strata(data,match):
        length=np.digitize(data['n'].to_numpy(),buckets)
        period=(data['prior_timestamp'].to_numpy()>=CUT).astype('int64')
        value=data['dom_cat'].to_numpy().astype('int64')*4096+data[match].to_numpy()
        return period*10000000+length*1000000+value
    times=pool['prior_timestamp'].to_numpy(); returns=pool['timestamp'].to_numpy(); users=pool['user_id'].to_numpy(); sizes=pool['n'].to_numpy()
    for input in (source,evals):
        m=len(input);owner=input['user_id'].to_numpy(); ts=input['prior_timestamp'].to_numpy(); current=input['timestamp'].to_numpy()
        lengths=input['n'].to_numpy(); selected=np.full(m,-1,np.int32); quality=np.zeros(m,'i1')
        for code,key in ((2,'dom_node'),(1,'dom_cat')):
            ids=strata(pool,key);group=strata(input,key)
            order=np.argsort(ids,kind='stable'); offsets=np.r_[0,np.flatnonzero(np.diff(ids[order]))+1,len(order)]
            eligible=np.flatnonzero((selected<0)&(input[key].to_numpy()>=0));sort=np.argsort(group[eligible],kind='stable')
            by_query=eligible[sort]; cut=np.r_[0,np.flatnonzero(np.diff(group[by_query]))+1,len(by_query)]
            lookup={ids[order[a]]:order[a:b] for a,b in zip(offsets[:-1],offsets[1:])}
            for a,b in zip(cut[:-1],cut[1:]):
                ix=by_query[a:b]
                if not len(ix):continue
                found=lookup.get(group[ix[0]])
                if found is None:continue
                v=np.searchsorted(times[found],ts[ix])
                # Choose from both sides of the true prior's timestamp, strictly before the actual current feed.
                poolidx=(v[:,None]+np.arange(-40,41)).clip(0,len(found)-1)
                cand=found[poolidx]
                gap=np.abs(times[cand].astype('i8')-ts[ix,None])
                ratio=(8+sizes[cand])/(8+lengths[ix,None])
                ok=(gap<=TIME_CALIPER)&(times[cand]<current[ix,None])&(returns[cand]<current[ix,None])&(users[cand]!=owner[ix,None])&(ratio>=.72)&(ratio<=1/.72)
                cost=np.where(ok,gap+.01*np.abs(sizes[cand].astype(int)-lengths[ix,None])+
                              (pool['prior_feed'].to_numpy()[cand]%9751)*1e-9,1e20)
                j=cost.argmin(1);keep=ok[np.arange(len(ix)),j]
                selected[ix[keep]]=cand[np.arange(len(ix))[keep],j[keep]];quality[ix[keep]]=code
        use=selected>=0
        r=input.filter(pl.Series(use)).select(*ID,'prior_feed','prior_timestamp').with_columns(
            pl.Series('donor_feed',pool['prior_feed'].to_numpy()[selected[use]]),
            pl.Series('donor_timestamp',times[selected[use]]),pl.Series('donor_return_timestamp',returns[selected[use]]),pl.Series('donor_uid',users[selected[use]]),pl.Series('donor_match',quality[use]))
        assert r.select(((pl.col('timestamp')>pl.col('donor_return_timestamp'))&(pl.col('donor_return_timestamp')>pl.col('donor_timestamp'))&(pl.col('user_id')!=pl.col('donor_uid'))).all()).item()
        pred.append(r)
    return pred


def concat(group):
    return pl.scan_parquet(str(STAGE/group/'*.parquet'))


def derive(split,rows,pairs,prior,priorcat,meta):
    more=['exposure','min_slot','y'] if split=='source' else []
    group=rows.filter(pl.col('node')>=0).group_by('feed_id','node').agg(pl.len().alias('current_n'),
          *([pl.col('y').sum(),pl.col('exposure').sum(),pl.col('pos').min().alias('min_slot')] if more else []))
    totals=(rows.group_by('feed_id').agg(pl.len().alias('current_total'),pl.col('node').filter(pl.col('node')>=0).n_unique().alias('current_topics')))
    cats=rows.group_by('feed_id',CAT).len('current_cat_n')
    result=(group.with_columns((pl.col('node')//64).alias(CAT),(pl.col('node')%64).alias('sid'))
           .join(pairs,on='feed_id',how='inner',validate='m:1').join(totals,on='feed_id',validate='m:1')
           .join(cats,on=['feed_id',CAT],validate='m:1'))
    for role in ('prior','donor'):
        fk=role+'_feed';suffix=role+'_n';catn=role+'_cat_n'
        p=prior.rename({'feed_id':fk,'n':suffix})
        c=priorcat.rename({'feed_id':fk,'n':catn})
        m=meta.select(pl.col('feed_id').alias(fk),pl.col('n').alias(role+'_total'),pl.col('topics').alias(role+'_topics'))
        result=(result.join(p,on=[fk,'node'],how='left',validate='m:1').join(c,on=[fk,CAT],how='left',validate='m:1')
               .join(m,on=fk,validate='m:1').with_columns(pl.col(suffix,catn).fill_null(0)))
    return result.with_columns((pl.col('prior_n')>0).sum().over('feed_id').alias('own_overlap'),
                               (pl.col('donor_n')>0).sum().over('feed_id').alias('donor_overlap')).sort('feed_id','node')


def file_hash(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check_stage_inputs(src,val,seen):
    stamp={'pipeline':'distinct-items-first-slot-chronological-v1','inventory_sha256':file_hash(INVENTORY),
           'book_sha256':file_hash(BOOK),'rosters':{}}
    for k,data in [('source',src),('validation',val),('earlier',seen)]:
        x=data.sort('feed_id').to_numpy().astype('<i8')
        stamp['rosters'][k]=hashlib.sha256(x.tobytes()).hexdigest()
    fp=STAGE/'inputs.json'
    if fp.exists() and json.loads(fp.read_text())!=stamp:
        raise ValueError('Raw source roster or SID codebook changed; a new staging directory is required')
    STAGE.mkdir(exist_ok=True,parents=True)
    if not fp.exists():fp.write_text(json.dumps(stamp,indent=2)+'\n')


def build():
    files=list(json.loads(INVENTORY.read_text()).values())
    assert len(files)==512
    WORK.mkdir(exist_ok=True)
    src,val,seen,report=roster(files)
    check_stage_inputs(src,val,seen)
    print('roster',report,flush=True)
    if not (STAGE/'complete').exists():
        stage(files,src,val,seen);(STAGE/'complete').write_text('512\n')
    pri=concat('prior').collect();cats=concat('prior-cat').collect();meta=concat('prior-meta').collect()
    # Persist the exact earlier-run check before overwriting either pair table.
    legacy=WORK/'previous-donor-availability.json'
    if not legacy.exists() and (WORK/'source-pairs.parquet').exists():
        old={}
        for name in ('source','val'):
            q=pl.read_parquet(WORK/(name+'-pairs.parquet'))
            if 'donor_return_timestamp' in q.columns:continue
            joined=q.join(src.select(pl.col('prior_feed').alias('donor_feed'),pl.col('timestamp').alias('donor_return')),on='donor_feed',validate='m:1')
            assert len(joined)==len(q)
            late=pl.col('donor_return')>pl.col('timestamp')
            tied=pl.col('donor_return')==pl.col('timestamp')
            old[name]={'matched_before_correction':len(q),'donor_return_later_than_context':joined.filter(late).height,
                       'donor_return_at_same_rounded_time':joined.filter(tied).height,'violated_strict_availability':joined.filter(late|tied).height}
        if len(old)==2:legacy.write_text(json.dumps(old,indent=2)+'\n')
    report['previous_donor_availability']=json.loads(legacy.read_text()) if legacy.exists() else None
    source,evalu=donor_map(src,val,meta)
    for name,part in [('source',source),('val',evalu)]:
        save(part,WORK/(name+'-pairs.parquet'))
        report[name+'_donor']={'eligible':len(src) if name=='source' else len(val),'matched':len(part),
          'same_dominant_topic':int((part['donor_match']==2).sum()),'only_same_dominant_category':int((part['donor_match']==1).sum()),
          'max_prior_donor_seconds':int((part['prior_timestamp']-part['donor_timestamp']).abs().max()),
          'donor_returns_verified_strictly_before_current':len(part.filter(pl.col('donor_return_timestamp')<pl.col('timestamp'))),
          'median_prior_donor_seconds':float((part['prior_timestamp']-part['donor_timestamp']).abs().median())}
    # Build full candidate flags without using validation outcomes. Last prior is anchored in train for every validation query.
    raw=pl.scan_parquet(str(VAL/'impressions/*.parquet')).select(*ID,'item_id','category_id').explode('item_id','category_id').rename({'category_id':CAT}).collect()
    keys=['user_id','item_id']; evusers=val['user_id'].unique().implode()
    seenval=concat('seen').filter(pl.col('user_id').is_in(evusers)).select(keys).unique().collect(engine='streaming')
    mapping=(raw.join(pl.read_parquet(MAPPING),on=['feed_id','item_id'],validate='1:1')
        .join(seenval.with_columns(pl.lit(True).alias('repeat_id')),on=keys,how='left',validate='m:1')
        .join(evalu.select('feed_id').with_columns(pl.lit(True).alias('paired')),on='feed_id',how='left',validate='m:1')
        .with_columns(pl.col('repeat_id','paired').fill_null(False)))
    assert len(mapping)==1389971 and mapping['feed_id'].n_unique()==14423
    assert len(mapping.filter(pl.col('node')>=0).filter(pl.col('node')//64!=pl.col(CAT)))==0
    save(mapping.select('feed_id','item_id','node','paired','repeat_id').sort('feed_id','item_id'),WORK/'candidates.parquet')
    evnew=mapping.filter(pl.col('paired')&~pl.col('repeat_id')&(pl.col('item_id')>0))
    v=derive('val',evnew,evalu,pri,cats,meta)
    save(v,WORK/'val.parquet')
    report['val_table']={'paired_feeds':len(evalu),'feeds_with_fresh_coded_id':v['feed_id'].n_unique(),'topic_rows':len(v),
           'paired_candidate_rows':int(mapping['paired'].sum()),'exact_repeats_on_paired':len(mapping.filter(pl.col('paired')&pl.col('repeat_id')))}
    # Streaming anti-join with every earlier known training offer, one transition per real source buyer.
    mask=source['feed_id'].implode()
    curr=concat('current').filter(pl.col('feed_id').is_in(mask))
    after=curr.join(concat('seen').select(keys),on=keys,how='anti')
    fresh=WORK/'source-fresh.parquet'
    after.sink_parquet(fresh,compression='zstd',engine='streaming')
    def positive_sum(frame):
        return frame.select(pl.col('y').sum()).collect().item()
    before=positive_sum(curr)
    yy=positive_sum(pl.scan_parquet(fresh))
    skipped=positive_sum(pl.scan_parquet(fresh).filter(pl.col('node')<0))
    report['target_counts']={'positive_unique_ids_before_exclusion':before,'positive_ids_removed_as_earlier_shown':before-yy,
      'positive_new_ids_without_topic':skipped,'positive_new_ids_with_topic':yy-skipped}
    # Partition generation keeps peak RAM bounded without duplicating large joins of the source exposure log.
    dest=WORK/'source-blocks';dest.mkdir(exist_ok=True)
    for block in range(16):
        ids=source.filter(pl.col('feed_id')%16==block)
        current=pl.scan_parquet(fresh).filter(pl.col('feed_id')%16==block).collect()
        tight=pl.concat([ids['prior_feed'],ids['donor_feed']]).unique().implode()
        result=derive('source',current,ids,pri.filter(pl.col('feed_id').is_in(tight)),cats.filter(pl.col('feed_id').is_in(tight)),meta.filter(pl.col('feed_id').is_in(tight)))
        save(result,dest/f'{block:02}.parquet')
    s=pl.scan_parquet(str(dest/'*.parquet'))
    s.sort('feed_id','node').sink_parquet(WORK/'source.partial.parquet',compression='zstd',engine='streaming')
    (WORK/'source.partial.parquet').replace(WORK/'source.parquet')
    totals=(s.group_by('feed_id','timestamp').agg(pl.col('y').sum().alias('positives'),pl.len().alias('topic_n'))
            .with_columns((pl.col('timestamp')>=CUT).alias('held')).group_by('held').agg(pl.len().alias('feeds'),pl.sum('topic_n'),
             pl.col('positives').sum(),(pl.col('positives')==0).sum().alias('feeds_without_new_coded_positive'))
            .sort('held').collect().to_dicts())
    report['source_table']=totals
    assert sum(x['positives'] for x in totals)==yy-skipped
    assert not set(source.filter(pl.col('timestamp')>=CUT)['user_id']).intersection(source.filter(pl.col('timestamp')<CUT)['user_id'])
    (HERE/'source-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('completed',report,flush=True)


def independent_audit():
    """Recompute all topic fields from literal lists on 24 random source/validation transitions."""
    from collections import Counter
    files=list(json.loads(INVENTORY.read_text()).values())
    rng=np.random.default_rng(495132)
    checks=[];trainbook=Codebook(TRAIN);valbook=Codebook(VAL)
    metadata={}
    for split in ('source','val'):
        pairs=pl.read_parquet(WORK/(split+'-pairs.parquet')).sort('feed_id')
        table=pl.scan_parquet(WORK/(split+'.parquet'))
        eligible=table.select('feed_id').unique().collect()['feed_id']
        pairs=pairs.filter(pl.col('feed_id').is_in(eligible.implode()))
        sample=pairs[rng.choice(len(pairs),12,replace=False)].sort('feed_id')
        checks.extend([(split,row) for row in sample.iter_rows(named=True)])
        for df in table.filter(pl.col('feed_id').is_in(sample['feed_id'].implode())).collect().partition_by('feed_id'):
            metadata[int(df['feed_id'][0])]={int(x['node']):x for x in df.iter_rows(named=True)}
    users=pl.Series([x[key] for _,x in checks for key in ('user_id','donor_uid')]).unique()
    donors=pl.Series([x['donor_feed'] for _,x in checks]).unique()
    load=(pl.scan_parquet(files).select(*ID,*LIST).filter(pl.col('user_id').is_in(users.implode())|pl.col('feed_id').is_in(donors.implode())).collect())
    old=list(load.iter_rows(named=True));byfeed={r['feed_id']:r for r in old}
    new=pl.scan_parquet(str(VAL/'impressions/*.parquet')).select(*ID,'item_id','category_id','item_id__embedding_idx').filter(pl.col('user_id').is_in(users.implode())).collect()
    valrows={r['feed_id']:r for r in new.iter_rows(named=True)}
    def entries(row,book):
        n=len(row['item_id']);pos=row.get('pos',list(range(n)));targets=row.get('target',[0]*n)
        node=book.nodes(row['item_id__embedding_idx'],row['category_id'])
        catalogue={}
        for j in sorted(range(n),key=lambda j:pos[j]):
            item=row['item_id'][j]
            if item<=0:continue
            if item not in catalogue:catalogue[item]=[row['category_id'][j],int(node[j]),pos[j],targets[j]]
            else:catalogue[item][3]=max(catalogue[item][3],targets[j])
        return catalogue
    max_error=0.;topics_checked=0
    for split,row in checks:
        actual=metadata[row['feed_id']]
        pred=[r for r in old if r['user_id']==row['user_id'] and r['timestamp']<row['timestamp']]
        nearest=max(r['timestamp'] for r in pred)
        assert [r['feed_id'] for r in pred if r['timestamp']==nearest]==[row['prior_feed']]
        assert row['user_id']!=byfeed[row['donor_feed']]['user_id'] and byfeed[row['donor_feed']]['timestamp']<row['timestamp']
        donor_returns=[r for r in old if r['user_id']==row['donor_uid'] and r['timestamp']==row['donor_return_timestamp']]
        assert len(donor_returns)==1 and row['donor_timestamp']<row['donor_return_timestamp']<row['timestamp']
        seen=set(i for r in pred for i in r['item_id'] if i>0)
        cur=byfeed[row['feed_id']] if split=='source' else valrows[row['feed_id']]
        current={k:v for k,v in entries(cur,trainbook if split=='source' else valbook).items() if k not in seen}
        prior=entries(byfeed[row['prior_feed']],trainbook);donor=entries(byfeed[row['donor_feed']],trainbook)
        curcodes={v[1] for v in current.values() if v[1]>=0};assert curcodes==set(actual)
        topics_checked+=len(curcodes)
        for label,mapping in [('current',current),('prior',prior),('donor',donor)]:
            nc=Counter(v[0] for v in mapping.values());nt=Counter(v[1] for v in mapping.values() if v[1]>=0)
            for code,a in actual.items():
                assert a[label+'_n']==nt[code] and a[label+'_cat_n']==nc[code//64] and a[label+'_total']==len(mapping)
                assert a[label+'_topics']==len(nt)
                if label!='current':
                    assert a['own_overlap' if label=='prior' else 'donor_overlap']==len(curcodes.intersection(nt))
        if split=='source':
            end=max(cur['pos'])
            for code,a in actual.items():
                vals=[v for v in current.values() if v[1]==code]
                assert a['y']==sum(v[3] for v in vals) and a['min_slot']==min(v[2] for v in vals)
                expected=sum(1/np.sqrt(1+min(v[2],150)/4)+(end-v[2]<=1) for v in vals)
                max_error=max(max_error,abs(a['exposure']-expected))
    assert max_error<1e-8
    report=json.loads((HERE/'source-audit.json').read_text())
    from ..choice_expert.evaluate import FIT_END,TUNE_END
    measurements={}
    s=pl.read_parquet(WORK/'source-pairs.parquet')
    v=pl.read_parquet(WORK/'val-pairs.parquet')
    ref=(s.filter(pl.col('timestamp')<CUT).select((pl.col('timestamp')-pl.col('prior_timestamp')).alias('gap'))['gap'].to_numpy()/86400)
    cutoff=float(np.quantile(ref,.95))
    for label,frame in [('source_fit',s.filter(pl.col('timestamp')<CUT)),('source_held',s.filter(pl.col('timestamp')>=CUT)),
            ('val_oof',v.filter(pl.col('timestamp')<=FIT_END)),('val_early',v.filter((pl.col('timestamp')>FIT_END)&(pl.col('timestamp')<=TUNE_END))),
            ('val_late',v.filter(pl.col('timestamp')>TUNE_END))]:
        prev=(frame['timestamp'].to_numpy()-frame['prior_timestamp'].to_numpy())/86400
        measurements[label]={'feeds':len(frame),'gap_days_p05_median_p95':np.quantile(prev,[.05,.5,.95]).tolist(),
                             'fraction_above_source_fit_gap_p95':float((prev>cutoff).mean())}
    report['transition_time_shift']=measurements
    report['output_sha256']={p.name:file_hash(p) for p in (WORK/'source.parquet',WORK/'val.parquet',WORK/'candidates.parquet',WORK/'source-pairs.parquet',WORK/'val-pairs.parquet')}
    report['independent_raw_replay']={'seed':495132,'source_feeds':12,'validation_feeds':12,'unique_topics':topics_checked,'max_exposure_error':max_error}
    (HERE/'source-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('checked literal raw feed replays',report['independent_raw_replay'],flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['audit']:independent_audit()
    elif not sys.argv[1:]:
        build()
        independent_audit()
    else:raise ValueError('Expected no arguments or audit')
