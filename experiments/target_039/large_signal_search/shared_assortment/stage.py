import json
from pathlib import Path
import numpy as np
import polars as pl

from ..episode_return.train import VAL,TRAIN,Codebook
from ..organic_choices.data import CUT
from experiments.target_039.intent_switch.teacher import CUTOFF

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-shared-assortment')
MANIFEST=Path('/tmp/avito-prospective-choices/inventory.json')
FILES=sorted(json.loads(MANIFEST.read_text()).values())
VFILES=sorted(str(p) for p in (VAL/'impressions').glob('*.parquet'))
DONOR_END=CUTOFF
HELD_START=DONOR_END+2*86400
KEY='feed_id'
ID='item_id'


def half(a):
    x=np.asarray(a,dtype=np.uint32)
    x=x^(x>>16);x*=np.uint32(0x7feb352d);x=x^(x>>15);x*=np.uint32(0x846ca68b)
    return ((x^(x>>16))&1).astype(np.int8)


def roster():
    m=pl.scan_parquet(FILES).select(KEY,'user_id','timestamp',pl.col(ID).list.len().alias('size')).collect()
    val=pl.scan_parquet(VFILES).select(KEY,'user_id','timestamp').collect()
    known=val.filter(pl.col('user_id')>0)['user_id'].unique()
    first=(m.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(known.implode()))
           .sort(['timestamp',KEY]).unique('user_id',keep='first',maintain_order=True))
    donors=first.filter(pl.col('timestamp')<DONOR_END).sort(KEY).with_row_index('doc')
    held=(first.filter(pl.col('timestamp')>=HELD_START).sort(pl.col(KEY).hash(seed=2111)).head(12000).sort(KEY))
    assert not np.intersect1d(donors['user_id'],held['user_id']).size and donors['timestamp'].max()<held['timestamp'].min()
    donors.write_parquet(WORK/'donors.parquet');held.write_parquet(WORK/'held.parquet')
    print('Donors, held',len(donors),len(held),flush=True)
    cols=[KEY,'user_id','timestamp',ID,'category_id','item_id__embedding_idx','target']
    valid=pl.read_parquet(VFILES,columns=cols)
    ordinary=pl.scan_parquet(FILES).select(cols).filter(pl.col(KEY).is_in(held[KEY].implode())).collect()
    parts=[]
    for name,frame,root in [('v',valid,VAL),('h',ordinary,TRAIN)]:
        data=frame.explode(*cols[3:]).with_columns(pl.lit(name).alias('wave'))
        code=Codebook(root)
        data=data.with_columns(pl.Series('node',code.nodes(data['item_id__embedding_idx'],data['category_id'])))
        parts.append(data.drop('item_id__embedding_idx'))
    q=(pl.concat(parts).sort('wave',KEY,ID).with_columns((pl.struct('wave',KEY).rle_id()).cast(pl.Int32).alias('q')))
    assert q.group_by('q').agg(pl.col('wave').n_unique()).select(pl.col('wave').max()).item()==1
    q.write_parquet(WORK/'query.parquet')
    np.column_stack((q['q'],q[ID],q['node'],half(q[ID]))).astype('i4').tofile(WORK/'rows.bin')
    terms=np.unique(q[ID].to_numpy());terms=terms[terms>0]
    np.save(WORK/'terms.npy',terms)
    out=q.filter(pl.col(ID)>0).select('q',ID).unique().sort('q',ID)
    np.column_stack((out['q'],np.searchsorted(terms,out[ID]),half(out[ID]))).astype('i4').tofile(WORK/'queries.bin')
    donors['size'].cast(pl.Int32).to_numpy().tofile(WORK/'sizes.bin')
    return donors,terms


def scan(donors,terms):
    keys=donors[KEY].to_numpy();n=0
    with (WORK/'edges.bin').open('wb') as writer:
        for j,path in enumerate(FILES):
            frame=pl.read_parquet(path,columns=[KEY,ID])
            ix=np.searchsorted(keys,frame[KEY].to_numpy())
            ok=keys[ix.clip(max=len(keys)-1)]==frame[KEY].to_numpy()
            ff=frame.with_columns(pl.Series('doc',ix)).filter(pl.Series(ok)).select('doc',ID).explode(ID)
            ids=ff[ID].to_numpy()
            term=np.searchsorted(terms,ids)
            valid=(ids>0)&(terms[term.clip(max=len(terms)-1)]==ids)
            z=pl.DataFrame({'doc':ff['doc'].to_numpy()[valid].astype('i4'),'term':term[valid].astype('i4')}).unique()
            batch=np.column_stack((z['term'],z['doc'])).astype('i4');batch.tofile(writer);n+=len(batch)
            if (j+1)%128==0:print('shards',j+1,'postings',n,flush=True)
    print('index postings',n,flush=True)


if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    d,t=roster()
    scan(d,t)
