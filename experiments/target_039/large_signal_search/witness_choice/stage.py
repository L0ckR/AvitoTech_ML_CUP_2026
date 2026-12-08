"""Stage ordinary real choices and chronologically available distinct earlier buyer histories."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..analog_witness.stage import FILES,KEY,ID,HIST,HI,HC,features,WORK as ANALOG
from ..shared_assortment.stage import DONOR_END
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-witness-choice')
CAND=[ID,'item_id__embedding_idx','category_id','f1','f2','f3','f4','f5']
H=[HIST,HI,HC,'history__event_type','history__event_source']
LABEL=['target','pos']
def stage(split):
    out=WORK/split;out.mkdir(exist_ok=True,parents=True)
    val=pl.scan_parquet(str(features.VAL/'*.parquet'))
    if split=='production':
        known=val.select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
        excluded=pl.read_parquet(ANALOG/'lag/roster.parquet',columns=['user_id'])['user_id']
        meta=(pl.scan_parquet(FILES).select(KEY,'user_id','timestamp').filter((pl.col('timestamp')>=DONOR_END)&(pl.col('user_id')>0))
              .filter(~pl.col('user_id').is_in(known.implode()) & ~pl.col('user_id').is_in(excluded.implode())).collect()
              .sort('timestamp',KEY).unique('user_id',keep='first',maintain_order=True)
              .sort(pl.col(KEY).hash(seed=55119)).head(90000).sort(KEY))
        meta.write_parquet(out/'roster.parquet')
        assert len(meta)==90000 and meta['user_id'].n_unique()==len(meta) and not meta['user_id'].is_in(known.implode()).any()
        raw=pl.scan_parquet(FILES).filter(pl.col(KEY).is_in(meta[KEY].implode()))
    elif split=='val':raw=val
    else:raw=pl.scan_parquet(str(features.TEST/'*.parquet'))
    lab=[k for k in LABEL if k in raw.collect_schema()];cols=[KEY,'user_id','timestamp','user_embedding',*CAND,*H,*lab]
    # Materialize in small batches to bound peak RSS on the production archive.
    if split=='production':
        directory=out/'parts';directory.mkdir(exist_ok=True)
        for j,p in enumerate(FILES):
            part=pl.scan_parquet(p).filter(pl.col(KEY).is_in(meta[KEY].implode())).select(cols).collect()
            part.write_parquet(directory/f'{j:04}.parquet')
        raw=pl.scan_parquet(str(directory/'*.parquet'))
    x=raw.select(cols).collect().sort(KEY).with_row_index('q')
    c=(x.select('q',*CAND,*lab).explode(*CAND,*lab).sort('q',ID,maintain_order=True))
    h=(x.select('q',*H,pl.int_ranges(0,pl.col(HIST).list.len()).alias('age'))
       .explode(*H,'age').filter(pl.col(HIST)>0).with_columns(pl.len().over('q',HIST).alias('repeat'))
       .unique(['q',HIST],keep='first',maintain_order=True).sort('q','age'))
    c.select(*CAND[:3]).fill_null(-1).to_numpy().astype('i4').tofile(out/'cand.bin')
    h.select(*H,'age','repeat').fill_null(-1).to_numpy().astype('i4').tofile(out/'hist.bin')
    n=x[ID].list.len().to_numpy();nh=np.bincount(h['q'],minlength=len(x))
    np.column_stack((x['user_id'],n,nh)).astype('i4').tofile(out/'counts.bin')
    c=c.with_columns(*[pl.when(pl.col(k).is_finite()).then(pl.col(k)).otherwise(None).alias(k) for k in CAND[3:]])
    emb=embeddings(RAW_TRAIN if split=='production' else (RAW_VAL if split=='val' else features.TEST.parent))
    u=np.asarray(x['user_embedding'].to_list(),dtype='f4')
    idx=c[CAND[1]].to_numpy();qq=c['q'].to_numpy();cos=np.full(len(idx),np.nan,'f4')
    for a in range(0,len(idx),20000):
        sl=slice(a,a+20000);v=np.asarray(emb[idx[sl].clip(0)],dtype='f4')
        user=u[qq[sl]]
        cos[sl]=(v*user).sum(1)/np.maximum(np.linalg.norm(v,axis=1)*np.linalg.norm(user,axis=1),1)
        cos[sl][idx[sl]<0]=np.nan
    c=(c.drop(CAND[1]).with_columns(pl.Series('cos',cos)).with_columns(
        *[(pl.col(k).rank('average').over('q')/pl.len().over('q')).cast(pl.Float32).alias('percent_'+k) for k in [*CAND[3:],'cos']])
       .join(x.select('q',KEY,'timestamp'),on='q',validate='m:1',maintain_order='left'))
    c.write_parquet(out/'rows.parquet')
    print(split,len(x),len(c),len(h),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split');stage(parser.parse_args().split)
