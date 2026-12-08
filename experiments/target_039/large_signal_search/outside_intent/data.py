import json
from pathlib import Path
import numpy as np
import polars as pl
from ..episode_return.train import Codebook,TRAIN,VAL
from ..organic_choices.data import H,CUT
from ..prospective_choices.data import roster
from ..prospective_choices.stage import WORK as PROS
from ..shared_assortment.stage import FILES,VFILES
from experiments.target_039.retrieval.action_coverage.collect import anchored_prefix

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-outside-intent')
FIELDS=[f'f{i}' for i in range(1,6)]
Q=['cos',*FIELDS]


def labels(pairs,code):
    bh=[H[i] for i in [0,3,4]]
    late=pl.read_parquet(PROS/'later.parquet',columns=['feed_id',*H]).rename({'feed_id':'next_feed_id',**{k:'next_'+k for k in H}})
    early=pl.read_parquet(PROS/'earlier.parquet',columns=['feed_id','item_id',*bh])
    view=pairs.select('feed_id','next_feed_id').join(late,on='next_feed_id',validate='1:1').join(early,on='feed_id',validate='1:1')
    out=[]; tot=0
    for r in view.iter_rows(named=True,buffer_size=256):
        before=tuple(zip(*(r[k] for k in bh)));after=tuple(zip(*(r['next_'+k] for k in bh)))
        pre=anchored_prefix(before,after)
        if pre is None:continue
        tot+=1
        seen=set(r[H[0]])|set(r['item_id'])
        for j in range(len(pre)-1,-1,-1):
            item,ty,source=pre[j]
            if item<=0 or item in seen:continue
            seen.add(item)
            if ty==1 and source==1:
                # If this first eligible outside event has no vector, skip the snapshot rather than looking farther.
                ix=r['next_'+H[1]][j];cat=r['next_'+H[2]][j]
                if ix>=0 and cat>=0:
                    out.append((r['feed_id'],item,ix,cat))
                break
    observed=pl.DataFrame(out,schema={k:pl.Int32 for k in ['feed_id','future_id','future_idx','future_category']},orient='row')
    observed=observed.with_columns(pl.Series('future_node',code.nodes(observed['future_idx'],observed['future_category'])))
    print('aligned, with outside labels',tot,len(observed),flush=True)
    return observed.filter(pl.col('future_node')>=0),tot


def features(frame,book):
    a=frame.select('feed_id','user_id','timestamp','user_embedding')
    fields=['item_id','category_id','item_id__embedding_idx','target',*FIELDS]
    items=frame.select('feed_id',*fields).explode(fields)
    idx=items['item_id__embedding_idx'].to_numpy()
    rs=np.repeat(np.arange(len(frame)),frame['item_id'].list.len().to_numpy())
    us=a['user_embedding'].explode().to_numpy().reshape(-1,128).astype('f4')
    us/=np.maximum(np.linalg.norm(us,axis=1)[:,None],1e-5)
    cosine=np.zeros(len(items),'f4')
    for start in range(0,len(idx),10000):
        sl=slice(start,start+10000);ii=idx[sl]; v=book.vec[ii.clip(0)].astype('f4')
        cosine[sl]=np.sum(v*us[rs[sl]],axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-5)*(ii>=0)
    key=['feed_id','node'];catkey=['feed_id','category_id']
    items=items.with_columns(pl.Series('node',book.nodes(idx,items['category_id'])),pl.Series('cos',cosine))
    groups=(items.filter(pl.col('node')>=0).sort('feed_id','category_id','item_id')
            .with_columns(pl.len().over('feed_id').alias('size'),pl.len().over(catkey).cast(pl.Int32).alias('cn'),
                          (pl.col('item_id').cum_count().over(catkey).cast(pl.Int32)-1).alias('j'),
                          *[(pl.col(k).rank('average').over('feed_id')/pl.len().over('feed_id')).cast(pl.Float32).alias('p'+k) for k in Q]))
    feats=[*Q,*['p'+k for k in Q]]
    shift=1+(pl.struct(catkey).hash(seed=21909) % (pl.col('cn')-1).clip(1).cast(pl.UInt64)).cast(pl.Int32)
    groups=groups.with_columns(((pl.col('j')+shift)%pl.col('cn')).alias('donor'))
    donor=groups.select(*catkey,pl.col('j').alias('donor'),*[pl.col(k).alias(k+'_s') for k in feats])
    groups=groups.join(donor,on=catkey+['donor'],how='left',validate='1:1',maintain_order='left')
    agg=[pl.len().alias('offered'),pl.col('size').first(),pl.col('cn').first(),pl.col('target').max().alias('current')]
    for suffix in ['','_s']:
        for k in feats:
            agg.extend([pl.col(k+suffix).mean().alias(k+'_mean'+suffix),pl.col(k+suffix).max().alias(k+'_max'+suffix)])
    table=(groups.group_by(key,maintain_order=True).agg(agg)
           .with_columns((pl.col('offered')/pl.col('size')).alias('share'),(pl.col('offered')/pl.col('cn')).alias('catshare'),
                         (pl.col('node')//64).alias('category'),(pl.col('node')%64).alias('sid'),
                         pl.len().over('feed_id').alias('choices')))
    hist=(frame.select('feed_id',*[pl.col(k).list.head(96) for k in H]).explode(H)
          .with_columns((pl.col('feed_id').cum_count().over('feed_id')-1).alias('depth'))
          .filter((pl.col(H[0])>0)&(pl.col(H[1])>=0)))
    hist=hist.with_columns(pl.Series('node',book.nodes(hist[H[1]],hist[H[2]]))).filter(pl.col('node')>=0)
    h=(hist.group_by(key).agg(pl.len().alias('history_count'),pl.col('depth').min().alias('depth'),
          pl.col(H[0]).n_unique().alias('nh'),*[(pl.col('depth')<k).sum().alias('rec'+str(k)) for k in [4,16,48]],
          (pl.col(H[4])==1).sum().alias('src1'),(pl.col(H[3])==1).sum().alias('type1')))
    table=table.join(h,on=key,how='left').with_columns(pl.col('depth').fill_null(100)).fill_null(0).join(a.drop('user_embedding'),on='feed_id',validate='m:1')
    return table,items.select('feed_id','item_id','node')


def main():
    WORK.mkdir(exist_ok=True)
    book=Codebook(TRAIN);pairs,_=roster(FILES)
    lab,aligned=labels(pairs,book);lab.write_parquet(WORK/'labels.parquet')
    ids=lab['feed_id']
    fields=['feed_id','timestamp','user_id','user_embedding','item_id','item_id__embedding_idx','category_id','target',*FIELDS,*H]
    table=[];numbers={'aligned':aligned,'first_outside_with_code':len(lab)}
    for j,path in enumerate(FILES):
        part=pl.scan_parquet(path).select(fields).filter(pl.col('feed_id').is_in(ids.implode())).collect()
        if not len(part):continue
        z,_=features(part,book)
        z=(z.join(lab.select('feed_id','future_node'),on='feed_id',validate='m:1')
            .with_columns((pl.col('node')==pl.col('future_node')).alias('future'))
            .filter(pl.col('future').any().over('feed_id')&(pl.col('choices')>=2)))
        table.append(z)
        if (j+1)%128==0:print('history+slate source',j+1,flush=True)
    pl.concat(table).write_parquet(WORK/'source.parquet')
    book=Codebook(VAL);vparts=[];cparts=[]
    for p in VFILES:
        z,c=features(pl.read_parquet(p,columns=fields),book);vparts.append(z.drop('current'));cparts.append(c)
    pl.concat(vparts).write_parquet(WORK/'val.parquet');pl.concat(cparts).write_parquet(WORK/'candidates.parquet')
    (HERE/'source.json').write_text(json.dumps(numbers,indent=2)+'\n')


if __name__=='__main__':main()
