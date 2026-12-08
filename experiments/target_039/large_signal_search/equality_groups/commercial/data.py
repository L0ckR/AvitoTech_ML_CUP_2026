"""A probability sample of actual exposed items, retaining every positive and full later control feeds."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from research.semantic_ids_20261118.quantize import assign,unit,HERE as BOOKS
from ...choice_expert import data as src
from ...market.graph import RAW_TRAIN,RAW_VAL,ROSTER,embeddings
from ..choice.cache import WORK as GEOMETRY
from ..choice.fields import dictionary,lookup
from ..replication import LOW,HIGH

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-commercial-demand')
TABLE=Path('/tmp/avito-f2-entity/refined.npz')
NUISANCE_END=1789084800  # Sep 11 UTC
DEMAND_END=1789603200    # Sep 17 UTC
RAW=[f'f{i}' for i in range(1,6)]


class Encoder:
    def __init__(self,root):
        self.emb=embeddings(root); self.mem=np.full(len(self.emb),-1,np.int8)
        with np.load(BOOKS/'codebooks.npz') as p: self.book=p['first']
    def get(self,ix):
        ok=ix>=0; valid=ix[ok]
        missing=np.unique(valid[self.mem[valid]<0])
        for a in range(0,len(missing),24000):
            k=missing[a:a+24000]; x=unit(self.emb[k]); self.mem[k]=np.where(x.any(1),1+assign(x,self.book),0)
        return np.where(ok,self.mem[ix.clip(0)],0)


def make_buyer(xt,history,code):
    h=lookup(code,history)
    top=np.zeros(len(h),np.int32)
    weight=np.exp2(-np.arange(h.shape[1])/12)
    # Only a weakly concentrated, single-event history abstains.
    for a in range(0,len(h),10000):
        hh=h[a:a+10000]; m=(hh[:,:,None]==hh[:,None,:])&(hh[:,:,None]>0)
        score=m@weight; win=np.argmax(score,axis=1)
        idx=np.arange(len(hh)); val=hh[idx,win]
        top[a:a+len(hh)]=np.where((m[idx,win].sum(1)>=2)&(score[idx,win]>=.35*((hh>0)*weight).sum(1)),val,0)
    return top


def pack(d,code,encoder,split,rng):
    val=split=='val'
    fields=['item_id','item_id__embedding_idx','category_id','target',*RAW]+([] if val else ['pos'])
    exp=d.with_columns(pl.col('item_id').list.len().alias('size')).explode(fields)
    exp=exp.with_columns(pl.Series('direct',lookup(code,exp['item_id'].to_numpy())))
    fv=['feed_id','f2']
    gold=(exp.filter((pl.col('direct')>0)&pl.col('f2').is_between(LOW,HIGH,closed='none'))
          .group_by(*fv,'direct').agg(pl.col('item_id').n_unique().alias('votes'))
          .sort('votes',descending=True).group_by(fv,maintain_order=True)
          .agg(pl.col('votes').sum().alias('m'),pl.first('votes','direct'))
          .filter((pl.col('votes')>=2)&(pl.col('votes')>=.85*pl.col('m')))
          .select(*fv,pl.col('direct').alias('proposed')))
    exp=exp.join(gold,on=fv,how='left').with_columns(
        pl.when(pl.col('direct')>0).then(pl.col('direct')).otherwise(pl.col('proposed').fill_null(0)).alias('market'),
        (pl.len().over(fv)/pl.col('size')).alias('bucket'))
    if not val:
        exp=exp.with_columns(pl.col('pos').max().over('feed_id').alias('last')).sort('feed_id','item_id','pos')
        y=exp['target'].to_numpy().astype(bool);t=exp['timestamp'].to_numpy()
        keep=(t>=DEMAND_END)|y|(rng.random(len(y))<.2)
        exp=exp.filter(keep).with_columns(pl.when((pl.col('timestamp')<DEMAND_END)&(pl.col('target')==0)).then(5).otherwise(1).cast(pl.Int8).alias('w'))
    else:
        exp=exp.with_columns(pl.lit(-1,dtype=pl.Int16).alias('pos'),pl.lit(-1,dtype=pl.Int16).alias('last'),pl.lit(1,dtype=pl.Int8).alias('w'))
    exp=exp.with_columns(pl.Series('sem',encoder.get(exp['item_id__embedding_idx'].to_numpy())))
    return exp.select('feed_id','timestamp','user_id','item_id','target','market','buyer','category_id','sem','pos','last','w','size','bucket',*RAW)


def main():
    WORK.mkdir(exist_ok=True)
    code,freq=dictionary(TABLE)
    for split,root in [('val',RAW_VAL),('train',RAW_TRAIN)]:
        dest=WORK/split;dest.mkdir(exist_ok=True)
        with np.load(src.WORK/f'{split}.npz') as p: f,t,u=[p[k] for k in ['feed','timestamp','uid']]
        with np.load(GEOMETRY/f'{split}_unchanging.npz') as p: hi=p['hist_item']
        by=make_buyer(f,hi,code)
        annual=pl.DataFrame({'feed_id':f,'buyer':by})
        if split=='train':
            seen=np.unique(u[t<DEMAND_END])
            eligible=(u>0)&((t<DEMAND_END)|((u%10==3)&~np.isin(u,seen)))
            annual=annual.filter(eligible)
        paths=sorted(json.loads(ROSTER.read_text()).values()) if split=='train' else sorted((root/'impressions').glob('*.parquet'))
        enc=Encoder(root)
        select=['feed_id','timestamp','user_id','item_id','item_id__embedding_idx','category_id','target',*RAW]+([] if split=='val' else ['pos'])
        for j,p in enumerate(paths):
            out=dest/(Path(p).stem+'.parquet')
            if out.exists(): continue
            d=pl.read_parquet(p,columns=select).join(annual,on='feed_id').sort('feed_id')
            rows=pack(d,code,enc,split,np.random.default_rng(46109+j))
            rows.write_parquet(out)
            if (j+1)%32==0: print(split,j+1,len(paths),flush=True)
    print('Candidate exposures ready',flush=True)


if __name__=='__main__': main()
