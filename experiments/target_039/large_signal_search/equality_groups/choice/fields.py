"""Construct equal-opportunity controls and candidate-specific affinity fields from earlier buyer actions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl

from .cache import WORK,HERE
from ...choice_expert import data as source
from ...market.graph import RAW_VAL,ROSTER
from ..replication import LOW,HIGH
from ....learner.fit import FIT_END,TUNE_END

SLATE=['size','bucket_fraction','group_fraction','group_size','bucket_f4_dev','bucket_f5_dev','group_f4_dev','group_f5_dev','group_category_fraction','direct','from_bucket','group_log_frequency']
VISUAL=['user_cos','max_history_cos','mean_history_cos','max_same_category_cos','recent_history_cos','history_category_share','history_coverage']
MATCH=['seen','history_count','share','recent_share','recency','cat_match_share','opportunity','group_max_cos','group_mean_cos',
       'group_recent_cos','delta_to_other_cos','history_x_f4','history_x_f5','group_cos_x_f4','group_cos_x_f5']


def dictionary(path):
    with np.load(path) as pack:
        ids,groups,conf=(pack[k] for k in ['ids','group','confidence'])
    ok=(groups>0)&(conf>=.6)
    entity,labels,counts=np.unique(groups[ok],return_inverse=True,return_counts=True)
    # A dense lookup avoids O(log N) search for every listing of the 61 million displayed rows.
    code=np.zeros(int(ids.max())+1,np.int32)
    code[ids[ok]]=labels+1
    return code,np.r_[0,counts]


def lookup(code,items):
    ok=(items>0)&(items<len(code))
    return np.where(ok,code[items.clip(0,len(code)-1)],0)


def context(path,code,freq,train,use):
    k=['item_id','category_id','f2','f4','f5']+(['pos'] if train else [])
    d=(pl.scan_parquet(path).select('feed_id',*k).filter(pl.col('feed_id').is_in(use.implode())).explode(k).collect())
    d=d.with_columns(pl.Series('original',lookup(code,d['item_id'].to_numpy())))
    fv=['feed_id','f2']
    gold=(d.filter((pl.col('original')>0)&pl.col('f2').is_between(LOW,HIGH,closed='none'))
          .group_by(*fv,'original').agg(pl.col('item_id').n_unique().alias('votes'))
          .sort('votes',descending=True).group_by(fv,maintain_order=True)
          .agg(pl.col('votes').sum().alias('total'),pl.first('votes','original'))
          .filter((pl.col('votes')>=2)&(pl.col('votes')>=.85*pl.col('total')))
          .select(*fv,pl.col('original').alias('inferred')))
    d=(d.join(gold,on=fv,how='left').with_columns(
        pl.when(pl.col('original')>0).then(pl.col('original')).otherwise(pl.col('inferred').fill_null(0)).alias('entity'),
        pl.len().over('feed_id').alias('size')))
    eg=['feed_id','entity']
    fields=[(pl.len().over(fv)/pl.col('size')).alias('bucket_fraction'),
            (pl.len().over(eg)/pl.col('size')).alias('group_fraction'),
            pl.len().over(eg).alias('group_size'),
            *( (pl.col(k)-pl.col(k).mean().over(g)).alias(p+'_'+k+'_dev')
               for p,g in [('bucket',fv),('group',eg)] for k in ['f4','f5']),
            (pl.len().over(*eg,'category_id')/pl.len().over(eg)).alias('group_category_fraction'),
            (pl.col('original')>0).alias('direct'),((pl.col('original')==0)&(pl.col('entity')>0)).alias('from_bucket')]
    d=d.with_columns(fields)
    deg=np.log1p(freq[d['entity'].to_numpy()])
    return d.with_columns(pl.Series('group_log_frequency',deg)).select('feed_id','item_id',*(['pos'] if train else []),'entity',*SLATE)


def slate_features(data,unchanged,split,code,freq):
    train=split=='train'
    if train:
        masks=data['mask']; ef=np.zeros_like(data['cand_idx'],np.int32)
        val=np.zeros((*masks.shape,len(SLATE)),np.float16)
        files=sorted(json.loads(ROSTER.read_text()).values())
    else:
        files=sorted((RAW_VAL/'impressions').glob('*.parquet')); ef=np.zeros(len(data['item']),np.int32)
        val=np.empty((len(ef),len(SLATE)),np.float16)
    for idx,p in enumerate(files):
        feed=pl.read_parquet(p,columns=['feed_id'])['feed_id'].to_numpy()
        ix=np.searchsorted(data['feed'],feed).clip(max=len(data['feed'])-1); ix=ix[data['feed'][ix]==feed]
        use=pl.Series('feed_id',data['feed'][ix])
        d=context(p,code,freq,train,use)
        if train:
            a,j=np.nonzero(masks[ix]); i=ix[a]
            keys=pl.DataFrame({'i':i,'j':j,'feed_id':data['feed'][i],'item_id':unchanged['item'][i,j],'pos':data['slot'][i,j]})
            d=keys.join(d,on=['feed_id','item_id','pos']).unique(['i','j'])
            assert len(d)==len(i)
            loc=(d['i'].to_numpy(),d['j'].to_numpy())
        else:
            d=d.sort('feed_id','item_id')
            sid=np.sort(ix); start=data['offset'][sid]; end=data['offset'][sid+1]
            loc=np.concatenate([np.arange(a,b) for a,b in zip(start,end)])
            np.testing.assert_array_equal(data['item'][loc],d['item_id'])
        ef[loc]=d['entity'].to_numpy(); val[loc]=d.select(SLATE).to_numpy()
    if train: return ef[masks],val[masks]
    return ef,val


def donor(group,hcat,time,freq):
    # Keep buyer history length, known/unknown mask, category, occurrence position and size of entity.
    valid=np.flatnonzero(group.ravel()>0)
    g=group.ravel()
    row,col=np.unravel_index(valid,group.shape)
    wave=(time[row]>FIT_END).astype(np.int32)+(time[row]>TUNE_END).astype(np.int32)
    size_band=np.digitize(freq[g[valid]],[4,16,64,256,1024,4096,16000,65000,240000])
    s=(((wave*128+hcat.ravel()[valid].astype(int))*5+np.digitize(col,[1,4,12,24]))*11+size_band)
    order=np.argsort(s,kind='stable')
    rng=np.random.default_rng(4925823)
    result=g.copy()
    for z in np.split(valid[order],np.flatnonzero(np.diff(s[order]))+1):
        if len(z)>1:
            a=rng.permutation(z)
            result[a]=g[np.roll(a,1)]
    return result.reshape(group.shape)


def buyer_features(known,category,entity,frac,within,sim,basecat,valid):
    match=(known==entity[:,None])&(entity[:,None]>0)
    n=match.sum(1); k=(known>0).sum(1)
    share=n/k.clip(1); w=np.exp2(-np.arange(match.shape[1],dtype=np.float32)/6)
    wm=match*w
    recent=wm.sum(1)/np.maximum(((known>0)*w).sum(1),.1)
    maxm=np.where(match,sim,-1).max(1)
    maxother=np.where((~match)&valid,sim,-1).max(1)
    mc=(sim*match).sum(1)/n.clip(1)
    proximity=np.where(n>0,np.maximum(0,maxm),0)
    return np.column_stack((n>0,np.log1p(n),share,recent,np.exp2(-np.argmax(match,axis=1)/6)*(n>0),
        (match&basecat).sum(1)/np.maximum((basecat&(known>0)).sum(1),1),
        np.log1p(share/(.03+frac)),maxm,mc,(sim*wm).sum(1)/np.maximum(wm.sum(1),.1),
        maxm-maxother, share*within[:,0],share*within[:,1],proximity*within[:,0],proximity*within[:,1])).astype(np.float16)


def build(split,table,dest):
    filename=dest/f'{split}.npz'
    if filename.exists(): return
    with np.load(source.WORK/f'{split}.npz') as p: d=dict(p)
    with np.load(WORK/f'{split}_unchanging.npz') as p: pre=dict(p)
    code,freq=dictionary(table)
    eg,context_fields=slate_features(d,pre,split,code,freq)
    print('Slate features ready',split,flush=True)
    hg=lookup(code,pre['hist_item']); hp=donor(hg,d['hcat'],d['timestamp'],freq)
    if split=='train':
        select=d['mask']
        fi,cj=np.nonzero(select)
        raw=d['raw'][select]; cat=d['cat'][select]; us=pre['u'][select]
    else:
        fi=np.repeat(np.arange(len(d['feed']),dtype=np.int32),np.diff(d['offset']))
        raw=d['raw'];cat=d['cat'];us=pre['u']
    real=np.empty((len(cat),len(MATCH)),np.float16); corr=np.empty_like(real)
    visual=np.empty((len(cat),len(VISUAL)),np.float16)
    for a in range(0,len(fi),16000):
        sl=slice(a,a+16000); target_feed=fi[sl]
        sim=pre['cos'][target_feed,cj[sl]].astype(np.float32) if split=='train' else pre['cos'][sl].astype(np.float32)
        hcat=d['hcat'][target_feed]
        category=cat[sl]; basecat=(hcat==category[:,None])&(hcat>=0); valid=hcat>=0
        kw=(category,eg[sl],context_fields[sl,2],context_fields[sl,6:8],sim,basecat,valid)
        real[sl]=buyer_features(hg[target_feed],*kw)
        corr[sl]=buyer_features(hp[target_feed],*kw)
        w=np.exp2(-np.arange(sim.shape[1],dtype=np.float32)/6)
        visual[sl]=np.column_stack((us[sl],np.where(valid,sim,-1).max(1),(sim*valid).sum(1)/valid.sum(1).clip(1),
             np.where(basecat,sim,-1).max(1),(sim*w*valid).sum(1)/(w*valid).sum(1).clip(.1),
             basecat.sum(1)/valid.sum(1).clip(1),(hg[target_feed]>0).sum(1)/valid.sum(1).clip(1)))
    features=np.column_stack((raw,context_fields,visual)).astype(np.float16)
    source.write(filename,{'common':features,'real':real,'donor':corr,'cat':cat,'entity':eg,'feed_idx':fi.astype(np.int32)})
    print('Wrote',filename,features.shape,real.shape,flush=True)


def output(table):
    with table.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()[:10]
    p=WORK/(table.stem+'_'+digest);p.mkdir(exist_ok=True,parents=True)
    return p


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--table',type=Path,required=True);args=ap.parse_args()
    dest=output(args.table)
    for s in ['val','train']: build(s,args.table,dest)
